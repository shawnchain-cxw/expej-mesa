/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Shawn Chain */
#include "pvr_native_tess_nir.h"

#include "compiler/nir/nir_builder.h"
#include "poly/geometry.h"

static int
tess_slot_size(const struct glsl_type *type, UNUSED bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

static nir_def *
vertex_word(nir_builder *b, nir_def *vertex, nir_def *slot)
{
   return nir_iadd(b, nir_imul_imm(b, vertex, PVR_NATIVE_TESS_VERTEX_WORDS),
                   nir_imul_imm(b, slot, 4));
}

static nir_def *
patch_word(nir_builder *b, nir_def *patch, nir_def *vertex,
           nir_def *slot, unsigned location, unsigned vertices)
{
   unsigned stride = PVR_NATIVE_TESS_PATCH_WORDS + vertices * PVR_NATIVE_TESS_VERTEX_WORDS;
   nir_def *base = nir_imul_imm(b, patch, stride);
   nir_def *word;
   if (location == VARYING_SLOT_TESS_LEVEL_OUTER ||
       location == VARYING_SLOT_TESS_LEVEL_INNER) {
      unsigned first = location == VARYING_SLOT_TESS_LEVEL_OUTER ? 0 : 4;
      word = nir_iadd_imm(b, nir_iadd_imm(b, slot, -(int)location), first);
   } else if (location >= VARYING_SLOT_PATCH0) {
      word = nir_iadd_imm(b, nir_imul_imm(b, nir_iadd_imm(b, slot, -VARYING_SLOT_PATCH0), 4), 8);
   } else {
      assert(vertex);
      word = nir_iadd_imm(b, vertex_word(b, vertex, slot), PVR_NATIVE_TESS_PATCH_WORDS);
   }
   return nir_iadd(b, base, word);
}

static nir_def *
read_words(nir_builder *b, unsigned binding, nir_def *word, unsigned components)
{
   return nir_load_ssbo(b, components, 32, nir_imm_int(b, binding), nir_imul_imm(b, word, 4),
                        .align_mul = 4);
}

static void
write_words(nir_builder *b, unsigned binding, nir_def *word, nir_def *value, unsigned mask)
{
   nir_store_ssbo(b, value, nir_imm_int(b, binding), nir_imul_imm(b, word, 4),
                  .align_mul = 4, .write_mask = mask);
}

struct tess_capture {
   unsigned first_vertex, vertices_per_instance;
};

static bool
capture_output(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   const struct tess_capture *capture = data;
   const unsigned location = nir_intrinsic_io_semantics(intr).location;
   assert(location < VARYING_SLOT_MAX && intr->src[0].ssa->bit_size == 32);
   nir_def *slot = nir_iadd_imm(b, nir_get_io_offset_src(intr)->ssa, location);
   nir_def *vertex = nir_iadd_imm(b, nir_load_vertex_id(b), -(int64_t)capture->first_vertex);
   if (capture->vertices_per_instance)
      vertex = nir_iadd(b, vertex, nir_imul_imm(b, nir_load_instance_id(b),
                                              capture->vertices_per_instance));
   nir_def *word = nir_iadd_imm(b, vertex_word(b, vertex, slot), nir_intrinsic_component(intr));
   write_words(b, PVR_NATIVE_TESS_VERTEX, word, intr->src[0].ssa, nir_intrinsic_write_mask(intr));
   nir_instr_remove(&intr->instr);
   return true;
}

nir_shader *
pvr_native_tess_capture(const nir_shader *vs, unsigned first_vertex, unsigned vertices_per_instance)
{
   nir_shader *nir = nir_shader_clone(NULL, vs);
   if (!nir)
      return NULL;
   nir->xfb_info = NULL;
   nir_lower_io(nir, nir_var_shader_out, tess_slot_size, nir_lower_io_lower_64bit_to_32);
   struct tess_capture capture = {first_vertex, vertices_per_instance};
   nir_shader_intrinsics_pass(nir, capture_output, nir_metadata_control_flow, &capture);
   nir_remove_dead_variables(nir, nir_var_shader_out, NULL);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   nir->info.num_ssbos = PVR_NATIVE_TESS_VERTEX + 1;
   nir->info.writes_memory = true;
   return nir;
}

struct tess_io {
   unsigned input_vertices, output_vertices;
   unsigned index_size, index_offset, first_index;
   unsigned patches_per_instance, vertices_per_instance;
};

static nir_def *
tess_input_index(nir_builder *b, const struct tess_io *io, nir_def *id)
{
   if (!io->index_size)
      return id;

   /* VDM and TCS use the same index stream. Sub-dword indices are read
    * through an aligned dword descriptor and extracted on the GPU.
    */
   nir_def *byte = nir_iadd_imm(b, nir_imul_imm(b, id, io->index_size), io->index_offset);
   nir_def *raw = read_words(b, PVR_NATIVE_TESS_INPUT_INDEX, nir_ushr_imm(b, byte, 2), 1);
   if (io->index_size < 4) {
      nir_def *shift = nir_imul_imm(b, nir_iand_imm(b, byte, 3), 8);
      raw = nir_iand_imm(b, nir_ushr(b, raw, shift), BITFIELD_MASK(io->index_size * 8));
   }
   return nir_iadd_imm(b, raw, -(int64_t)io->first_index);
}

static nir_def *
tess_patch_id(nir_builder *b, const struct tess_io *io, bool control)
{
   if (!control)
      return nir_udiv_imm(b, nir_load_vertex_id(b), POLY_TES_PATCH_ID_STRIDE);

   nir_def *group = nir_load_workgroup_id(b);
   nir_def *patch = nir_channel(b, group, 0);
   if (io->patches_per_instance)
      patch = nir_iadd(b, patch, nir_imul_imm(b, nir_channel(b, group, 1),
                                             io->patches_per_instance));
   return patch;
}

static bool
lower_tess_io(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct tess_io *io = data;
   const bool control = b->shader->info.stage == MESA_SHADER_TESS_CTRL;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *value = NULL;
   nir_def *vertex = NULL;
   unsigned location, binding = PVR_NATIVE_TESS_DATA;
   bool store = false;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_invocation_id:
      value = nir_channel(b, nir_load_local_invocation_id(b), 0);
      goto replace;
   case nir_intrinsic_load_patch_vertices_in:
      value = nir_imm_int(b, control ? io->input_vertices : io->output_vertices);
      goto replace;
   case nir_intrinsic_load_primitive_id:
      value = control ? nir_channel(b, nir_load_workgroup_id(b), 0) :
         tess_patch_id(b, io, false);
      if (!control && io->patches_per_instance)
         value = nir_umod(b, value, nir_imm_int(b, io->patches_per_instance));
      goto replace;
   case nir_intrinsic_load_tess_coord_xy: {
      nir_def *id = nir_load_vertex_id(b);
      nir_def *patch = nir_udiv_imm(b, id, POLY_TES_PATCH_ID_STRIDE);
      nir_def *local = nir_iand_imm(b, id, POLY_TES_PATCH_ID_STRIDE - 1);
      nir_def *start = read_words(b, PVR_NATIVE_TESS_OFFSETS, patch, 1);
      nir_def *point = nir_imul_imm(b, nir_iadd(b, start, local), 2);
      value = nir_fmul_imm(b, nir_u2f32(b, read_words(b, PVR_NATIVE_TESS_COORDS, point, 2)),
                          1.0f / 65536.0f);
      goto replace;
   }
   case nir_intrinsic_load_tess_level_outer:
      location = VARYING_SLOT_TESS_LEVEL_OUTER;
      break;
   case nir_intrinsic_load_tess_level_inner:
      location = VARYING_SLOT_TESS_LEVEL_INNER;
      break;
   case nir_intrinsic_load_per_vertex_input:
      vertex = intr->src[0].ssa;
      if (control)
         binding = PVR_NATIVE_TESS_VERTEX;
      location = nir_intrinsic_io_semantics(intr).location;
      break;
   case nir_intrinsic_load_per_vertex_output:
      vertex = intr->src[0].ssa;
      location = nir_intrinsic_io_semantics(intr).location;
      break;
   case nir_intrinsic_store_per_vertex_output:
      if (!control)
         return false;
      vertex = intr->src[1].ssa;
      location = nir_intrinsic_io_semantics(intr).location;
      store = true;
      break;
   case nir_intrinsic_store_output:
      if (!control)
         return false;
      location = nir_intrinsic_io_semantics(intr).location;
      store = true;
      break;
   case nir_intrinsic_load_input:
      location = nir_intrinsic_io_semantics(intr).location;
      break;
   case nir_intrinsic_load_output:
      if (!control)
         return false;
      location = nir_intrinsic_io_semantics(intr).location;
      break;
   default:
      return false;
   }

   if (location == VARYING_SLOT_BOUNDING_BOX0 || location == VARYING_SLOT_BOUNDING_BOX1) {
      /* The primitive bounding box is an optional rasterization optimization. */
      assert(store);
      nir_instr_remove(&intr->instr);
      return true;
   }
   nir_src *offset = nir_get_io_offset_src(intr);
   nir_def *slot = offset ? nir_iadd_imm(b, offset->ssa, location) : nir_imm_int(b, location);
   nir_def *patch = tess_patch_id(b, io, control);
   nir_def *word;
   if (binding == PVR_NATIVE_TESS_VERTEX) {
      nir_def *group = nir_load_workgroup_id(b);
      nir_def *id = nir_iadd(b, nir_imul_imm(b, nir_channel(b, group, 0), io->input_vertices), vertex);
      id = tess_input_index(b, io, id);
      if (io->vertices_per_instance)
         id = nir_iadd(b, id, nir_imul_imm(b, nir_channel(b, group, 1), io->vertices_per_instance));
      word = vertex_word(b, id, slot);
   } else {
      word = patch_word(b, patch, vertex, slot, location, io->output_vertices);
   }
   if (nir_intrinsic_has_component(intr))
      word = nir_iadd_imm(b, word, nir_intrinsic_component(intr));

   if (store) {
      assert(intr->src[0].ssa->bit_size == 32);
      write_words(b, binding, word, intr->src[0].ssa, nir_intrinsic_write_mask(intr));
      nir_instr_remove(&intr->instr);
      return true;
   }
   assert(intr->def.bit_size == 32);
   value = read_words(b, binding, word, intr->def.num_components);

replace:
   nir_def_replace(&intr->def, value);
   return true;
}

static void
tess_lower_io(nir_shader *nir, const struct tess_io *io, bool control)
{
   nir_lower_system_values(nir);
   nir_lower_io(nir, nir_var_shader_in | (control ? nir_var_shader_out : 0),
                tess_slot_size, nir_lower_io_lower_64bit_to_32);
   nir_shader_intrinsics_pass(nir, lower_tess_io, nir_metadata_control_flow, (void *)io);
   nir_remove_dead_variables(nir, nir_var_shader_in | (control ? nir_var_shader_out : 0), NULL);
}

nir_shader *
pvr_native_tess_control(const nir_shader *tcs, unsigned patch_vertices,
                        unsigned index_size, unsigned index_offset, unsigned first_index,
                        unsigned patches_per_instance, unsigned vertices_per_instance)
{
   nir_shader *nir = nir_shader_clone(NULL, tcs);
   if (!nir)
      return NULL;
   const struct tess_io io = {
      .input_vertices = patch_vertices, .output_vertices = nir->info.tess.tcs_vertices_out,
      .index_size = index_size, .index_offset = index_offset, .first_index = first_index,
      .patches_per_instance = patches_per_instance, .vertices_per_instance = vertices_per_instance,
   };
   tess_lower_io(nir, &io, true);
   nir->info.stage = MESA_SHADER_COMPUTE;
   memset(&nir->info.cs, 0, sizeof(nir->info.cs));
   nir->info.workgroup_size[0] = io.output_vertices;
   nir->info.workgroup_size[1] = nir->info.workgroup_size[2] = 1;
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   nir->info.num_ssbos = PVR_NATIVE_TESS_DATA + 1;
   return nir;
}

nir_shader *
pvr_native_tess_evaluate(const nir_shader *tes, unsigned tcs_vertices, unsigned patches_per_instance)
{
   nir_shader *nir = nir_shader_clone(NULL, tes);
   if (!nir)
      return NULL;
   const struct tess_io io = {
      .output_vertices = tcs_vertices, .patches_per_instance = patches_per_instance,
   };
   nir_lower_tess_coord_z(nir, nir->info.tess._primitive_mode == TESS_PRIMITIVE_TRIANGLES);
   tess_lower_io(nir, &io, false);
   nir->info.stage = MESA_SHADER_VERTEX;
   memset(&nir->info.vs, 0, sizeof(nir->info.vs));
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   nir->info.num_ssbos = PVR_NATIVE_TESS_DATA + 1;
   return nir;
}
