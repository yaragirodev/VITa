//! Triangle inputs for a rasterizer without native barycentrics. A geometry
//! stage supplies ordinary interpolants for the weights, and flat copies of
//! only the corner values a pixel shader reads.

use super::bitcode::{Attr, Term, V};
use super::container::SigElement;
use super::shader::{Geometry, Shader};
use crate::ShaderError;
use crate::dxbc::{Container, FourCC};

const WEIGHTS: &str = "LARPWEIGHTS";
const CORNER: &str = "LARPCORNER";
const PACKED_WEIGHTS: &str = "LARPPACKEDWEIGHTS";
const PACKED_CORNER: &str = "LARPPACKEDCORNER";
const REGISTERS: u32 = 32;

thread_local! {
    static ENABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) fn generated(e: &SigElement) -> bool {
    matches!(
        e.name.as_str(),
        WEIGHTS | CORNER | PACKED_WEIGHTS | PACKED_CORNER
    )
}

fn packed(e: &SigElement) -> bool {
    matches!(e.name.as_str(), PACKED_WEIGHTS | PACKED_CORNER)
}

/// Emit a pixel shader with additional ordinary triangle inputs instead of
/// using the rasterizer's optional barycentric operations.
pub fn with_triangle_inputs<R>(emit: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            ENABLED.set(self.0);
        }
    }
    let _restore = Restore(ENABLED.replace(true));
    emit()
}

pub(super) fn enabled() -> bool {
    ENABLED.get()
}

/// Whether the translator's DXIL declares the optional Barycentrics feature.
pub fn needs_barycentrics(dxil: &[u8]) -> bool {
    Container::parse(dxil).ok().is_some_and(|c| {
        c.part(FourCC::SFI0)
            .and_then(|p| p.data.first_chunk::<8>())
            .is_some_and(|bits| u64::from_le_bytes(*bits) & 0x2_0000 != 0)
    })
}

fn extra_input(
    inputs: &mut Vec<SigElement>,
    name: &str,
    index: u32,
    interp: u8,
    comp: u8,
    cols: u8,
) -> Result<usize, &'static str> {
    if let Some(id) = inputs
        .iter()
        .position(|e| e.name == name && e.index == index)
    {
        return Ok(id);
    }
    let first = inputs
        .iter()
        .filter(|e| !generated(e))
        .filter_map(|e| e.row)
        .max()
        .map_or(0, |row| row + 1);
    // A row beyond the host limit is only a temporary identity. The pixel
    // shader packs these after all interpolation modes are known.
    let (row, col) = (first..2 * REGISTERS)
        .find_map(|row| {
            let mut used = 0u8;
            for e in inputs.iter().filter(|e| e.row == Some(row)) {
                if e.interp != interp {
                    return None;
                }
                used |= ((1 << e.cols) - 1) << e.col;
            }
            (0..=4 - cols)
                .find(|&col| used & (((1 << cols) - 1) << col) == 0)
                .map(|col| (row, col))
        })
        .ok_or("triangle inputs exceed the pixel shader's signature")?;
    let id = inputs.len();
    inputs.push(SigElement {
        name: name.into(),
        index,
        kind: 0,
        comp,
        interp,
        row: Some(row),
        col,
        cols,
        usage: 0,
        half: false,
    });
    Ok(id)
}

/// Repack an overflowing signature by interpolation mode. Element IDs used
/// in `loadInput` stay in place. Only their registers, and the names of the
/// generated elements that refer to those registers, change.
pub(super) fn compact(inputs: &mut [SigElement]) -> Result<(), &'static str> {
    if !inputs.iter().any(|e| e.row.is_some_and(|r| r >= REGISTERS)) {
        return Ok(());
    }
    if !inputs.iter().any(generated)
        || inputs
            .iter()
            .any(|e| e.row.is_none() || !matches!(e.kind, 0 | 3 | 6 | 7 | 13) || e.interp == 0)
    {
        return Err("triangle inputs exceed the pixel shader's signature");
    }
    let mut corners = Vec::new();
    for (id, e) in inputs.iter().enumerate().filter(|(_, e)| e.name == CORNER) {
        let (base, col) =
            corner_source(inputs, e.index).ok_or("a triangle corner with no source pixel input")?;
        corners.push((id, base, col, e.index % 2));
    }
    // Remove only the unread tail of an ordinary source element. Keep its
    // ID and at least one component, and retain everything a corner reads.
    let mut used: Vec<_> = inputs.iter().map(|e| e.usage).collect();
    for &(_, base, col, _) in &corners {
        used[base] |= 1 << col;
    }
    for (e, used) in inputs.iter_mut().zip(used) {
        if e.kind == 0 && !generated(e) {
            e.cols = e.cols.min((u8::BITS - used.leading_zeros()).max(1) as u8);
        }
    }
    let mut order: Vec<_> = (0..inputs.len()).collect();
    order.sort_by_key(|&id| {
        let e = &inputs[id];
        (e.kind != 3, e.interp, std::cmp::Reverse(e.cols))
    });
    let mut rows: Vec<(u8, u8)> = Vec::new();
    for id in order {
        let e = &mut inputs[id];
        let row = rows
            .iter()
            .position(|&(mode, cols)| mode == e.interp && cols + e.cols <= 4);
        let row = match row {
            Some(row) => row,
            None if rows.len() < REGISTERS as usize => {
                rows.push((e.interp, 0));
                rows.len() - 1
            }
            None => return Err("triangle inputs exceed the pixel shader's signature"),
        };
        e.row = Some(row as u32);
        e.col = rows[row].1;
        rows[row].1 += e.cols;
        if e.name == WEIGHTS {
            e.name = PACKED_WEIGHTS.into();
        }
    }
    for (id, base, col, corner) in corners {
        let e = &inputs[base];
        let channel = e.row.expect("compacted input") * 4 + u32::from(e.col + col);
        inputs[id].name = PACKED_CORNER.into();
        inputs[id].index = channel * 2 + corner;
    }
    Ok(())
}

fn corner_source(inputs: &[SigElement], index: u32) -> Option<(usize, u8)> {
    let (row, col) = (index / 8, (index / 2 % 4) as u8);
    let base = inputs.iter().position(|e| {
        e.kind == 0 && !generated(e) && e.row == Some(row) && (e.col..e.col + e.cols).contains(&col)
    })?;
    Some((base, col - inputs[base].col))
}

pub(super) fn weights(inputs: &mut Vec<SigElement>, mode: u8) -> Result<usize, &'static str> {
    extra_input(inputs, WEIGHTS, u32::from(mode), mode, 9, 2)
}

pub(super) fn corner(
    inputs: &mut Vec<SigElement>,
    id: usize,
    col: u8,
    vertex: u8,
) -> Result<usize, &'static str> {
    let e = &inputs[id];
    let row = e
        .row
        .ok_or("a corner value without a pixel input register")?;
    if e.kind != 0 || !matches!(e.comp, 4 | 5 | 9) {
        return Err("a corner value of a system input or unsupported type");
    }
    let channel = row * 4 + u32::from(e.col + col);
    let index = channel * 2 + u32::from(vertex - 1);
    extra_input(inputs, CORNER, index, 1, e.comp, 1)
}

fn sig(dxil: &[u8], part: FourCC) -> Result<Vec<SigElement>, ShaderError> {
    let c = Container::parse(dxil)?;
    c.part(part)
        .map_or_else(|| Ok(Vec::new()), |p| super::signature(p.data))
}

/// The geometry stage for a VS and a PS emitted with [`with_triangle_inputs`].
/// An ordinary PS needs no additional stage.
pub fn triangle_inputs_gs(vs: &[u8], ps: &[u8]) -> Result<Option<Vec<u8>>, ShaderError> {
    let mut pixel = sig(ps, FourCC::ISG1)?;
    if !pixel.iter().any(generated) {
        return Ok(None);
    }
    let c = Container::parse(ps)?;
    if let Some(psv) = c.part(FourCC::PSV0) {
        super::signature_interpolation(psv.data, &mut pixel, false)?;
    } else if pixel.iter().any(packed) {
        return Err(ShaderError::Malformed("no packed pixel interpolation data"));
    }
    let mut inputs = sig(vs, FourCC::OSG1)?;
    if let Some(psv) = Container::parse(vs)?.part(FourCC::PSV0) {
        super::vertex_output_interpolation(psv.data, &mut inputs)?;
    }
    build(inputs, &pixel).map(Some)
}

#[derive(Clone, Copy)]
enum Source {
    Vertex { input: usize, col_offset: u8 },
    Weights,
    Corner { input: usize, col: u8, vertex: u32 },
    Primitive,
}

/// Emits the pass-through + barycentric geometry shader linking `inputs` (VS or
/// expanded-mesh `OSG1`) to `ps` (`triangle_pixel` `ISG1`), forwarding only the
/// elements `ps` reads plus rasterizer system values (`SV_Position` and any
/// clip/cull/slice outputs) so unconsumed producer rows never collide with
/// generated `LARPWEIGHTS`/`LARPCORNER` registers.
fn build(mut inputs: Vec<SigElement>, ps: &[SigElement]) -> Result<Vec<u8>, ShaderError> {
    let unsupported = |what| ShaderError::Unsupported { offset: 0, what };
    let repacked = ps.iter().any(packed);
    if inputs.iter().any(|e| e.row.is_none())
        || !inputs
            .iter()
            .any(|e| e.kind == 3 && e.comp == 9 && e.cols == 4)
    {
        return Err(unsupported(
            "triangle inputs without a packed vertex signature and position",
        ));
    }
    if repacked && inputs.iter().any(|e| !matches!(e.kind, 0 | 3 | 6 | 7)) {
        return Err(unsupported(
            "compacted triangle inputs with extra vertex system values",
        ));
    }
    for e in &mut inputs {
        e.usage = (1 << e.cols) - 1;
    }
    let mut outputs: Vec<SigElement> = Vec::new();
    let mut sources: Vec<Source> = Vec::new();
    let free_row = |outputs: &[SigElement], preferred: Option<u32>| -> Option<u32> {
        if let Some(r) = preferred
            && r < REGISTERS
            && !outputs.iter().any(|o| o.row == Some(r))
        {
            return Some(r);
        }
        (0..REGISTERS).find(|&r| !outputs.iter().any(|o| o.row == Some(r)))
    };

    // Pass 1: all allocated PS inputs so unallocated system values (`SV_PrimitiveID`)
    // placed in pass 2 never claim a row already assigned to `LARPWEIGHTS`/`LARPCORNER`.
    let mut unallocated_prim = false;
    for (idx, e) in ps.iter().enumerate() {
        let (source, interp, col_override) = match e.name.as_str() {
            WEIGHTS | PACKED_WEIGHTS if (2..=7).contains(&e.index) && e.comp == 9 && e.cols == 2 => {
                (Source::Weights, e.index as u8, None)
            }
            CORNER | PACKED_CORNER if e.cols == 1 => {
                let (base_id, col) = corner_source(ps, e.index)
                    .ok_or_else(|| unsupported("a triangle corner with no source pixel input"))?;
                let base = &ps[base_id];
                let input = inputs
                    .iter()
                    .position(|v| {
                        v.name.eq_ignore_ascii_case(&base.name)
                            && v.index == base.index
                            && v.kind == 0
                            && v.comp == e.comp
                            && v.col <= base.col + col
                            && v.col + v.cols > base.col + col
                    })
                    .ok_or_else(|| {
                        unsupported("a triangle corner with no matching vertex output")
                    })?;
                (
                    Source::Corner {
                        input,
                        col: base.col + col - inputs[input].col,
                        vertex: e.index % 2 + 1,
                    },
                    1,
                    None,
                )
            }
            WEIGHTS | CORNER | PACKED_WEIGHTS | PACKED_CORNER => {
                return Err(unsupported("an invalid triangle input"));
            }
            _ if matches!(e.kind, 0 | 3 | 6 | 7) => {
                let input = inputs
                    .iter()
                    .position(|v| {
                        v.name.eq_ignore_ascii_case(&e.name)
                            && v.index == e.index
                            && v.kind == e.kind
                            && v.comp == e.comp
                            && v.col <= e.col
                            && v.col + v.cols >= e.col + e.cols
                    })
                    .ok_or_else(|| {
                        unsupported(if repacked {
                            "a compacted pixel input with no matching vertex output"
                        } else {
                            "a pixel input with no matching vertex output"
                        })
                    })?;
                let interp = if e.interp != 0 {
                    e.interp
                } else {
                    inputs[input].interp
                };
                // Rasterizer needs all four position components even if PS only reads a subset.
                let full_pos = e.kind == 3
                    && inputs[input].cols == 4
                    && !ps
                        .iter()
                        .enumerate()
                        .any(|(j, o)| j != idx && o.row == e.row);
                let (out_col, out_cols, col_offset) = if full_pos {
                    (0, 4, 0)
                } else {
                    (e.col, e.cols, e.col - inputs[input].col)
                };
                (
                    Source::Vertex { input, col_offset },
                    interp,
                    Some((out_col, out_cols)),
                )
            }
            _ if e.kind == 10 => {
                if e.row.is_none() {
                    unallocated_prim = true;
                    continue;
                }
                (Source::Primitive, 1, None)
            }
            _ => continue,
        };
        let (out_col, out_cols) = col_override.unwrap_or((e.col, e.cols));
        if e.row.is_none()
            || outputs.iter().any(|o| {
                o.row == e.row
                    && (o.interp != interp
                        || (o.col < out_col + out_cols && out_col < o.col + o.cols))
            })
        {
            return Err(unsupported(
                "a triangle input overlaps a geometry output register",
            ));
        }
        outputs.push(SigElement {
            row: e.row,
            col: out_col,
            cols: out_cols,
            interp,
            usage: (1 << out_cols) - 1,
            ..e.clone()
        });
        sources.push(source);
    }

    // Pass 2: rasterizer-consumed outputs from `inputs` (`SV_Position`, slice indices,
    // clip/cull distances) not already declared by `ps`, keeping their preferred row when free.
    for (input, v) in inputs.iter().enumerate() {
        let needed_for_raster = match v.kind {
            3 => !outputs.iter().any(|o| o.kind == 3),
            4..=7 => !outputs.iter().any(|o| {
                o.kind == v.kind && o.index == v.index && o.name.eq_ignore_ascii_case(&v.name)
            }),
            _ => false,
        };
        if !needed_for_raster {
            continue;
        }
        let row = free_row(&outputs, v.row)
            .ok_or_else(|| unsupported("triangle inputs exceed the pixel shader's signature"))?;
        outputs.push(SigElement {
            row: Some(row),
            ..v.clone()
        });
        sources.push(Source::Vertex {
            input,
            col_offset: 0,
        });
    }
    // Pass 3: unallocated `SV_PrimitiveID` takes any remaining free row.
    if unallocated_prim {
        for e in ps.iter().filter(|e| e.kind == 10 && e.row.is_none()) {
            let row = free_row(&outputs, None)
                .ok_or_else(|| unsupported("triangle inputs exceed the pixel shader's signature"))?;
            outputs.push(SigElement {
                row: Some(row),
                interp: 1,
                usage: (1 << e.cols) - 1,
                ..e.clone()
            });
            sources.push(Source::Primitive);
        }
    }
    if !outputs.iter().any(|e| e.kind == 3) {
        return Err(unsupported("triangle geometry output without a position"));
    }
    let mut s = Shader::new(false);
    s.geometry = Some(Geometry { max_vertices: 3 });
    s.inputs = inputs;
    s.outputs = outputs;
    let b = s.entry;
    let mut corners: Vec<Option<V>> = vec![None; sources.len()];
    for (id, source) in sources.iter().enumerate() {
        corners[id] = match *source {
            Source::Corner { input, col, vertex } => {
                Some(super::rect::load(&mut s, input, col, vertex))
            }
            Source::Primitive => {
                Some(s.op(b, "primitiveID.i32", Attr::ReadNone, s.t.i32, 108, &[]))
            }
            _ => None,
        };
    }
    let stream = s.m.i8(0);
    for vertex in 0..3 {
        for (id, source) in sources.iter().enumerate() {
            let op = if s.outputs[id].comp == 9 {
                "storeOutput.f32"
            } else {
                "storeOutput.i32"
            };
            for col in 0..s.outputs[id].cols {
                let value = match *source {
                    Source::Vertex { input, col_offset } => {
                        super::rect::load(&mut s, input, col_offset + col, vertex)
                    }
                    Source::Weights => s.m.f32(if vertex == u32::from(col) + 1 {
                        1.0f32.to_bits()
                    } else {
                        0
                    }),
                    _ => corners[id].unwrap(),
                };
                let args = [s.m.i32(id as u32), s.m.i32(0), s.m.i8(col), value];
                s.op(b, op, Attr::NoUnwind, s.t.void, 5, &args);
            }
        }
        s.op(b, "emitStream", Attr::NoUnwind, s.t.void, 97, &[stream]);
    }
    s.m.terminate(b, Term::Ret);
    Ok(s.finish())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn elem(name: &str, index: u32, kind: u8, comp: u8, interp: u8, row: Option<u32>, cols: u8) -> SigElement {
        SigElement {
            name: name.into(),
            index,
            kind,
            comp,
            interp,
            row,
            col: 0,
            cols,
            usage: (1 << cols) - 1,
            half: false,
        }
    }

    #[test]
    fn unused_producer_output_does_not_collide_with_weights() {
        let vs = vec![
            elem("SV_Position", 0, 3, 9, 4, Some(0), 4),
            elem("PARAM", 0, 0, 9, 2, Some(1), 4),
            elem("PARAM", 1, 0, 9, 1, Some(2), 4),
        ];
        let mut ps = vec![
            elem("SV_Position", 0, 3, 9, 4, Some(0), 4),
            elem("PARAM", 0, 0, 9, 2, Some(1), 4),
        ];
        weights(&mut ps, 2).expect("weights slot");
        assert_eq!(ps.last().unwrap().row, Some(2));
        let dxil = build(vs, &ps).expect("unused VS row 2 must not collide with LARPWEIGHTS");
        let c = Container::parse(&dxil).unwrap();
        let out = super::super::signature(c.part(FourCC::OSG1).unwrap().data).unwrap();
        assert_eq!(out.len(), 3);
        assert!(out.iter().any(|e| e.name == WEIGHTS && e.row == Some(2)));
    }

    #[test]
    fn missing_ps_position_and_unallocated_prim_id_do_not_collide() {
        let vs = vec![
            elem("SV_Position", 0, 3, 9, 4, Some(0), 4),
            elem("PARAM", 0, 0, 9, 2, Some(1), 2),
        ];
        let mut ps = vec![
            elem("SV_PrimitiveID", 0, 10, 5, 1, None, 1),
            elem("PARAM", 0, 0, 9, 2, Some(1), 2),
        ];
        weights(&mut ps, 2).expect("weights slot");
        let dxil = build(vs, &ps).expect("missing SV_Position and unallocated prim id");
        let c = Container::parse(&dxil).unwrap();
        let out = super::super::signature(c.part(FourCC::OSG1).unwrap().data).unwrap();
        assert!(out.iter().any(|e| e.kind == 3 && e.row == Some(0)));
        assert!(out.iter().any(|e| e.kind == 10 && e.row.is_some_and(|r| r != 1 && r != 2)));
        assert!(out.iter().any(|e| e.name == WEIGHTS && e.row == Some(2)));
    }
}
