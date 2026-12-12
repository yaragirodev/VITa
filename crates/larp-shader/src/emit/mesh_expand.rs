//! Compute-shader meshlet expansion and a vertex shader that pulls triangle
//! corners and per-primitive outputs from the expansion scratch buffer.

use super::HostShader;
use super::bitcode::{Attr, Bin, Cast, Term, V, pred};
use super::container::SigElement;
use super::shader::{SLOT_MESH_DATA, Shader};
use crate::ShaderError;
use crate::native::{HwStage, StageIo};

pub(super) const CULLED: u32 = 1 << 31;

pub struct MeshExpansion {
    pub compute: HostShader,
    pub vertex: HostShader,
    pub bytes_per_group: u32,
    pub vertices_per_group: u32,
}

#[derive(Clone, Copy)]
pub(super) struct Layout {
    pub bytes_per_group: u32,
    pub vertices: u32,
    pub primitives: u32,
    pub has_clip_marker: bool,
    vertex_stride: u32,
    prim_stride: u32,
    prim_data_offset: u32,
    vertex_data_offset: u32,
}

impl Layout {
    pub(super) fn new(
        io: &StageIo,
        outputs: &[SigElement],
        prims: &[SigElement],
    ) -> Result<Self, ShaderError> {
        let unsupported = |what| ShaderError::Unsupported { offset: 0, what };
        let StageIo::Ms(mesh) = io else {
            return Err(unsupported("mesh expansion of a non-mesh program"));
        };
        if mesh.topology != 2
            || !(1..=128).contains(&mesh.threads)
            || !(1..=256).contains(&mesh.max_vertices)
            || !(1..=256).contains(&mesh.max_primitives)
            || outputs
                .iter()
                .any(|e| !matches!(e.kind, 0 | 3 | 6 | 7) || e.row.is_none_or(|r| r >= 32))
            || prims
                .iter()
                .any(|e| e.kind != 0 || e.row.is_none_or(|r| r >= 32))
            || !outputs
                .iter()
                .any(|e| e.kind == 3 && e.comp == 9 && e.col == 0 && e.cols == 4)
        {
            return Err(unsupported(
                "mesh expansion requires triangle output, a position, and packed registers",
            ));
        }
        let vertex_rows = outputs.iter().filter_map(|e| e.row).max().map_or(0, |r| r + 1);
        let prim_rows = prims.iter().filter_map(|e| e.row).max().map_or(0, |r| r + 1);
        if vertex_rows + prim_rows > 32 {
            return Err(unsupported(
                "mesh expansion vertex and primitive outputs exceed 32 registers",
            ));
        }
        let has_clip_marker = outputs.iter().any(|e| matches!(e.kind, 6 | 7));
        let vertex_stride = (1 + u32::from(has_clip_marker)) * 4 + vertex_rows * 16;
        let prim_stride = prim_rows * 16;
        let prim_data_offset = mesh.max_primitives * 4;
        let vertex_data_offset = prim_data_offset + mesh.max_primitives * prim_stride;
        Ok(Self {
            bytes_per_group: vertex_data_offset + mesh.max_vertices * vertex_stride,
            vertices: mesh.max_vertices,
            primitives: mesh.max_primitives,
            has_clip_marker,
            vertex_stride,
            prim_stride,
            prim_data_offset,
            vertex_data_offset,
        })
    }

    pub(super) fn group_base(self, s: &mut Shader, group: V) -> V {
        let stride = s.m.i32(self.bytes_per_group);
        s.m.bin(s.entry, Bin::Mul, group, stride)
    }

    pub(super) fn primitive_at(self, s: &mut Shader, block: usize, base: V, primitive: V) -> V {
        offset(s, block, base, primitive, 4, 0)
    }

    pub(super) fn primitive_data_at(self, s: &mut Shader, block: usize, base: V, primitive: V) -> V {
        offset(s, block, base, primitive, self.prim_stride, self.prim_data_offset)
    }

    /// The first dword is zero until this invocation exports all of position.
    pub(super) fn vertex_at(self, s: &mut Shader, block: usize, base: V, vertex: V) -> V {
        offset(
            s,
            block,
            base,
            vertex,
            self.vertex_stride,
            self.vertex_data_offset,
        )
    }

    pub(super) fn component(self, e: &SigElement, col: u8) -> u32 {
        4 * (1 + u32::from(self.has_clip_marker))
            + e.row.expect("packed mesh output") * 16
            + u32::from(e.col + col) * 4
    }

    pub(super) fn prim_component(self, e: &SigElement, col: u8) -> u32 {
        e.row.expect("packed mesh primitive output") * 16 + u32::from(e.col + col) * 4
    }

    pub(super) fn clear_vertex(self, s: &mut Shader, block: usize, at: V) {
        let zero = s.m.i32(0);
        if !self.has_clip_marker {
            write(s, block, at, zero);
        } else {
            write_words(s, block, at, &[zero, zero]);
        }
    }
}

fn offset(s: &mut Shader, block: usize, base: V, index: V, stride: u32, tail: u32) -> V {
    let stride = s.m.i32(stride);
    let step = s.m.bin(block, Bin::Mul, index, stride);
    let at = s.m.bin(block, Bin::Add, base, step);
    let tail = s.m.i32(tail);
    s.m.bin(block, Bin::Add, at, tail)
}

pub(super) fn write(s: &mut Shader, block: usize, at: V, value: V) {
    write_words(s, block, at, &[value]);
}

pub(super) fn write_words(s: &mut Shader, block: usize, at: V, values: &[V]) {
    let output = s.root_uav_handle(SLOT_MESH_DATA);
    let undef = s.m.undef(s.t.i32);
    let mut words = [undef; 4];
    words[..values.len()].copy_from_slice(values);
    let (mask, alignment) = (s.m.i8((1 << values.len()) - 1), s.m.i32(4));
    s.op(
        block,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[
            output, at, undef, words[0], words[1], words[2], words[3], mask, alignment,
        ],
    );
}

fn load(s: &mut Shader, block: usize, at: V, mask: u8) -> V {
    let input = s.root_srv_handle(SLOT_MESH_DATA);
    let undef = s.m.undef(s.t.i32);
    let (mask, alignment) = (s.m.i8(mask), s.m.i32(4));
    s.op(
        block,
        "rawBufferLoad.f32",
        Attr::ReadOnly,
        s.t.res_ret,
        139,
        &[input, at, undef, mask, alignment],
    )
}

fn word(s: &mut Shader, block: usize, loaded: V, index: u32) -> V {
    let value = s.m.extract(block, loaded, index);
    s.m.cast(block, Cast::Bitcast, value, s.t.i32)
}

fn read(s: &mut Shader, block: usize, at: V) -> V {
    let loaded = load(s, block, at, 1);
    word(s, block, loaded, 0)
}

/// VertexID selects the corner and InstanceID selects the meshlet. Every
/// corner makes the same validity decision, including the vertex-written
/// masks, so an invalid primitive always has zero area.
pub(super) fn vertex_shader(
    layout: Layout,
    outputs: Vec<SigElement>,
    prims: Vec<SigElement>,
) -> HostShader {
    let mut s = Shader::new(false);
    let vertex_rows = outputs.iter().filter_map(|e| e.row).max().map_or(0, |r| r + 1);
    let vertex_count = outputs.len();
    let orig_prims = prims.clone();
    s.outputs = outputs;
    for mut p in prims {
        p.row = p.row.map(|r| vertex_rows + r);
        p.interp = 1;
        s.outputs.push(p);
    }
    for (row, (name, kind)) in [("SV_VertexID", 1), ("SV_InstanceID", 2)]
        .into_iter()
        .enumerate()
    {
        s.inputs.push(SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp: 5,
            interp: 0,
            row: Some(row as u32),
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        });
    }
    let b = s.entry;
    let mut id = |slot| {
        let args = [s.m.i32(slot), s.m.i32(0), s.m.i8(0), s.m.undef(s.t.i32)];
        s.op(b, "loadInput.i32", Attr::ReadNone, s.t.i32, 4, &args)
    };
    let (vertex, group) = (id(0), id(1));
    let base = layout.group_base(&mut s, group);
    let three = s.m.i32(3);
    let primitive = s.m.bin(b, Bin::UDiv, vertex, three);
    let corner = s.m.bin(b, Bin::URem, vertex, three);
    let primitive_at = layout.primitive_at(&mut s, b, base, primitive);
    let packed = read(&mut s, b, primitive_at);
    let zero = s.m.i32(0);
    let one_f = s.m.i32(1f32.to_bits());
    let limit = s.m.i32(layout.vertices);
    let mask = s.m.i32(super::corner_index_mask());
    let prim_ok = s.m.cmp(b, pred::SGE, packed, zero);

    let check_corners = s.m.new_block();
    let emit_valid = s.m.new_block();
    let emit_degenerate = s.m.new_block();
    let done = s.m.new_block();
    s.m.terminate(b, Term::CondBr(prim_ok, check_corners, emit_degenerate));

    let mut valid: Option<V> = None;
    let mut at = layout.vertex_at(&mut s, check_corners, base, zero);
    for k in 0..3 {
        let shift = s.m.i32(k * 10);
        let shifted = s.m.bin(check_corners, Bin::LShr, packed, shift);
        let index = s.m.bin(check_corners, Bin::And, shifted, mask);
        let in_bounds = s.m.cmp(check_corners, pred::IULT, index, limit);
        let safe = s.m.select(check_corners, in_bounds, index, zero);
        let address = layout.vertex_at(&mut s, check_corners, base, safe);
        let loaded = load(
            &mut s,
            check_corners,
            address,
            if !layout.has_clip_marker { 1 } else { 3 },
        );
        let mut written = word(&mut s, check_corners, loaded, 0);
        if layout.has_clip_marker {
            let clip_written = word(&mut s, check_corners, loaded, 1);
            written = s.m.bin(check_corners, Bin::And, written, clip_written);
        }
        let written = s.m.cmp(check_corners, pred::NE, written, zero);
        let reachable = s.m.bin(check_corners, Bin::And, in_bounds, written);
        valid = Some(match valid {
            None => reachable,
            Some(prev) => s.m.bin(check_corners, Bin::And, prev, reachable),
        });
        let k = s.m.i32(k);
        let select = s.m.cmp(check_corners, pred::EQ, corner, k);
        at = s.m.select(check_corners, select, address, at);
    }
    s.m.terminate(
        check_corners,
        Term::CondBr(valid.expect("three corners"), emit_valid, emit_degenerate),
    );

    let prim_data_base = (!orig_prims.is_empty())
        .then(|| layout.primitive_data_at(&mut s, emit_valid, base, primitive));
    for id in 0..s.outputs.len() {
        let e = &mut s.outputs[id];
        e.usage = (1 << e.cols) - 1;
        let cols = e.cols;
        let start_col = e.col;
        let float = e.comp == 9;
        let position = e.kind == 3;
        let (base_ptr, rel_offset) = if id < vertex_count {
            (at, layout.component(&s.outputs[id], 0))
        } else {
            let orig = &orig_prims[id - vertex_count];
            (prim_data_base.expect("primitive data"), layout.prim_component(orig, 0))
        };
        let offset = s.m.i32(rel_offset);
        // A signature element's components occupy consecutive dwords.
        let address = s.m.bin(emit_valid, Bin::Add, base_ptr, offset);
        let loaded = load(&mut s, emit_valid, address, (1 << cols) - 1);
        for col in 0..cols {
            let val = word(&mut s, emit_valid, loaded, col.into());
            let (name, val) = if float {
                (
                    "storeOutput.f32",
                    s.m.cast(emit_valid, Cast::Bitcast, val, s.t.f32),
                )
            } else {
                ("storeOutput.i32", val)
            };
            let args = [s.m.i32(id as u32), zero, s.m.i8(col), val];
            s.op(emit_valid, name, Attr::NoUnwind, s.t.void, 5, &args);
        }
        // Degenerate path: zero-area triangle with no buffer loads.
        for col in 0..cols {
            let val = if position && start_col + col == 3 {
                one_f
            } else {
                zero
            };
            let (name, val) = if float {
                (
                    "storeOutput.f32",
                    s.m.cast(emit_degenerate, Cast::Bitcast, val, s.t.f32),
                )
            } else {
                ("storeOutput.i32", val)
            };
            let args = [s.m.i32(id as u32), zero, s.m.i8(col), val];
            s.op(emit_degenerate, name, Attr::NoUnwind, s.t.void, 5, &args);
        }
    }
    s.m.terminate(emit_valid, Term::Br(done));
    s.m.terminate(emit_degenerate, Term::Br(done));
    s.m.terminate(done, Term::Ret);
    HostShader {
        stage: HwStage::Vs,
        dxil: s.finish(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: vec![SLOT_MESH_DATA],
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0, 0],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
    }
}
