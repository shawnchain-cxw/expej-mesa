/*
 * Copyright (c) 2026 Shawn Chain
 * SPDX-License-Identifier: MIT
 */

#include "nir/nir_builder.h"
#include "pco_internal.h"
#include <float.h>
#include <math.h>

/* Bounds on non-NaN FP32 results. Unknown includes NaNs. The wider
 * proof cell also covers rounding in the guard's unpack and subtraction. */
#define CELL_PAD 0x1p-15
#define UNKNOWN ((struct bounds){ NAN, NAN })
struct bounds {
   double lo, hi;
};

struct expression {
   nir_intrinsic_instr *sample, *pack, *store;
   struct bounds *scalar;
   struct bounds rgba[4];
};

static struct bounds singleton(double x)
{
   return (struct bounds){ x, x };
}

static struct bounds value(struct expression *e, nir_scalar s)
{
   s = nir_scalar_resolved(s.def, s.comp);
   if (s.def == &e->sample->def)
      return s.comp < 4 ? e->rgba[s.comp] : UNKNOWN;
   if (nir_scalar_is_const(s)) {
      if (s.def->bit_size == 1)
         return singleton(nir_scalar_as_uint(s) != 0);
      if (s.def->bit_size == 32)
         return singleton(nir_scalar_as_float(s));
   }
   return s.def->num_components == 1 ? e->scalar[s.def->index] : UNKNOWN;
}

static struct bounds src(struct expression *e, nir_alu_instr *a, unsigned i)
{
   struct bounds v =
      value(e, nir_get_scalar(a->src[i].src.ssa, a->src[i].swizzle[0]));
   /* A denormal operand can flush before arithmetic, including when a
    * large multiplier would otherwise make its result normal. */
   if (v.lo > 0.0 && v.lo < FLT_MIN)
      v.lo = 0.0;
   if (v.hi < 0.0 && v.hi > -FLT_MIN)
      v.hi = 0.0;
   return v;
}

/* Outward error, including flush-to-zero, the host bound calculation and
 * the FP32 backend. Reject finite overflow rather than assume saturation. */
static double outward(double x, bool up, double units)
{
   if (!isfinite(x))
      return x;
   if (fabs(x) > FLT_MAX / 2)
      return NAN;
   double err = fabs(x) * units * 0x1p-23 + 2.0 * FLT_MIN;
   return up ? x + err : x - err;
}

static struct bounds product(struct bounds a, struct bounds b)
{
   /* Zero may be inside an interval rather than at one of its endpoints. */
   if ((a.lo <= 0.0 && a.hi >= 0.0 && (isinf(b.lo) || isinf(b.hi))) ||
       (b.lo <= 0.0 && b.hi >= 0.0 && (isinf(a.lo) || isinf(a.hi))))
      return UNKNOWN;
   double p[] = { a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi };
   struct bounds r = { p[0], p[0] };
   for (unsigned i = 0; i < ARRAY_SIZE(p); ++i) {
      if (isnan(p[i]))
         return UNKNOWN;
      r.lo = fmin(r.lo, p[i]);
      r.hi = fmax(r.hi, p[i]);
   }
   return r;
}

static struct bounds sum(struct bounds a, struct bounds b)
{
   if ((a.lo == -INFINITY && b.hi == INFINITY) ||
       (b.lo == -INFINITY && a.hi == INFINITY))
      return UNKNOWN;
   return (struct bounds){ outward(a.lo + b.lo, false, 3.0),
                           outward(a.hi + b.hi, true, 3.0) };
}

static double log_bound(double x, bool up)
{
   if (x < 0.0 || !isfinite(x))
      return NAN;
   if (x == 0.0)
      return -INFINITY;
   /* A subnormal may flush to zero before the logarithm. */
   if (x < FLT_MIN && !up)
      return -INFINITY;
   double y = log2(x);
   double err = fabs(y) * 8.0 * 0x1p-23 + 0x1p-20;
   return up ? y + err : y - err;
}

static double exp_bound(double x, bool up)
{
   if (x == -INFINITY)
      return 0.0;
   if (!(x < 126.0))
      return NAN;
   if (x < -140)
      return up ? 2.0 * FLT_MIN : 0.0;
   /* GLSL highp exp2 permits (3+2*abs(x)) ULP. On this domain the
    * inflated upper and lower envelopes are increasing functions of x. */
   return fmax(0.0, outward(exp2(x), up, 8.0 + 4.0 * fabs(x)));
}

static struct bounds evaluate(struct expression *e, nir_alu_instr *alu)
{
   struct bounds a = src(e, alu, 0);
   if (isnan(a.lo) || isnan(a.hi))
      return UNKNOWN;
   switch (alu->op) {
   case nir_op_fsat:
      return (struct bounds){ CLAMP(a.lo, 0.0, 1.0), CLAMP(a.hi, 0.0, 1.0) };
   case nir_op_frcp:
      if (a.lo <= 0.0 && a.hi >= 0.0)
         return UNKNOWN;
      return (struct bounds){ outward(1.0 / a.hi, false, 5.0),
                              outward(1.0 / a.lo, true, 5.0) };
   case nir_op_flog2:
      return (struct bounds){ log_bound(a.lo, false), log_bound(a.hi, true) };
   case nir_op_fexp2:
      return (struct bounds){ exp_bound(a.lo, false), exp_bound(a.hi, true) };
   case nir_op_bcsel:
      if (a.lo == a.hi)
         return src(e, alu, a.lo != 0.0 ? 1 : 2);
      return UNKNOWN;
   default:
      break;
   }
   if (nir_op_infos[alu->op].num_inputs < 2)
      return UNKNOWN;
   struct bounds b = src(e, alu, 1);
   if (isnan(b.lo) || isnan(b.hi))
      return UNKNOWN;
   switch (alu->op) {
   case nir_op_fneu: {
      nir_scalar x =
         nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
      nir_scalar y =
         nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
      return nir_scalar_equal(x, y) ? singleton(0.0) : UNKNOWN;
   }
   case nir_op_fmax:
      return (struct bounds){ fmax(a.lo, b.lo), fmax(a.hi, b.hi) };
   case nir_op_fmin:
      return (struct bounds){ fmin(a.lo, b.lo), fmin(a.hi, b.hi) };
   case nir_op_fmul:
   case nir_op_ffma: {
      struct bounds p = product(a, b);
      struct bounds c = alu->op == nir_op_ffma ? src(e, alu, 2)
                                               : singleton(0.0);
      if (alu->op == nir_op_ffma) {
         p.lo = outward(p.lo, false, 2.0);
         p.hi = outward(p.hi, true, 2.0);
      }
      return sum(p, c);
   }
   case nir_op_fadd:
      return sum(a, b);
   default:
      return UNKNOWN;
   }
}

/* Prove each output code over the whole cell, leaving other RGB inputs
 * free to range over the entire guard domain. No separability assumption. */
static bool preserved(struct expression *e,
                      unsigned channel,
                      unsigned code,
                      bool transparent)
{
   for (unsigned i = 0; i < 3; ++i)
      e->rgba[i] = (struct bounds){ -CELL_PAD, 1.0 + CELL_PAD };
   e->rgba[3] = singleton(transparent ? 0.0 : 1.0);
   if (!transparent)
      e->rgba[channel] =
         (struct bounds){ code / 255.0 - CELL_PAD, code / 255.0 + CELL_PAD };
   for (nir_instr *i = nir_instr_next(&e->sample->instr); i != &e->pack->instr;
        i = nir_instr_next(i)) {
      if (i->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(i);
      if (alu->def.num_components == 1)
         e->scalar[alu->def.index] = evaluate(e, alu);
   }
   struct bounds r = value(e, nir_get_scalar(e->pack->src[0].ssa, channel));
   /* Leave slack for the UNORM conversion itself, reject half-way ties. */
   return !isnan(r.lo) && !isnan(r.hi) &&
          (!code || r.lo * 255.0 > code - 0.499) &&
          (code == 255 || r.hi * 255.0 < code + 0.499);
}

bool pco_guard_unorm_color(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!exec_list_is_singular(&impl->body))
      return false;
   struct expression e = { 0 };
   unsigned expensive = 0;
   nir_foreach_instr (i, nir_start_block(impl)) {
      if (i->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(i);
         if (in->intrinsic == nir_intrinsic_smp_pco) {
            if (e.sample || in->def.bit_size != 32 ||
                in->def.num_components != 4)
               return false;
            e.sample = in;
         } else if (!e.sample) {
            continue;
         } else if (in->intrinsic == nir_intrinsic_pack_pco && !e.pack &&
                    nir_intrinsic_format(in) == PIPE_FORMAT_R8G8B8A8_UNORM &&
                    in->src[0].ssa->num_components == 4) {
            e.pack = in;
         } else if (in->intrinsic == nir_intrinsic_store_output && e.pack &&
                    in->src[0].ssa == &e.pack->def &&
                    nir_src_is_const(in->src[1]) && !nir_instr_next(i)) {
            e.store = in;
         } else {
            return false;
         }
      } else if (e.sample && i->type == nir_instr_type_alu && !e.pack) {
         nir_op op = nir_instr_as_alu(i)->op;
         expensive += op == nir_op_flog2 || op == nir_op_fexp2;
      } else if (e.sample && i->type != nir_instr_type_load_const) {
         return false;
      }
   }
   if (!e.store || expensive < 6)
      return false;
   nir_scalar alpha = nir_scalar_resolved(e.pack->src[0].ssa, 3);
   if (alpha.def != &e.sample->def || alpha.comp != 3)
      return false;

   nir_index_ssa_defs(impl);
   if (impl->ssa_alloc > 512)
      return false;
   struct bounds values[512];
   for (unsigned i = 0; i < impl->ssa_alloc; i++)
      values[i] = UNKNOWN;
   e.scalar = values;
   bool opaque = true, transparent = true;
   for (unsigned c = 0; c < 3; ++c) {
      transparent &= preserved(&e, c, 0, true);
      for (unsigned v = 0; opaque && v < 256; ++v)
         opaque = preserved(&e, c, v, false);
   }
   if (!opaque && !transparent)
      return false;

   nir_instr *tail = nir_instr_next(&e.sample->instr);
   nir_builder b = nir_builder_at(nir_after_instr(&e.sample->instr));
   nir_def *sample = &e.sample->def;
   nir_def *packed =
      nir_pack_pco(&b, sample, .format = PIPE_FORMAT_R8G8B8A8_UNORM);
   nir_def *center =
      nir_unpack_pco(&b, 4, packed, .format = PIPE_FORMAT_R8G8B8A8_UNORM);
   nir_def *alpha_word = nir_channel(&b, sample, 3);
   nir_def *clear = nir_ieq_imm(&b, alpha_word, 0);
   nir_def *solid = nir_ieq_imm(&b, alpha_word, 0x3f800000);
   nir_def *hit = transparent && opaque ? nir_ior(&b, clear, solid)
                  : transparent         ? clear
                                        : solid;
   /* A squared norm below the radius bounds every individual channel.
    * The gap to CELL_PAD covers rounding in unpack, subtraction and FMA.
    * An unordered or infinite component fails the single ordered test. */
   nir_def *distance = NULL;
   for (unsigned i = 0; i < 3; ++i) {
      nir_def *delta =
         nir_fsub(&b, nir_channel(&b, sample, i), nir_channel(&b, center, i));
      distance = distance ? nir_ffma(&b, delta, delta, distance)
                          : nir_fmul(&b, delta, delta);
   }
   const float radius = CELL_PAD * 0.875f;
   hit = nir_iand(&b, hit, nir_flt_imm(&b, distance, radius * radius));
   nir_if *guard = nir_push_if(&b, hit);
   guard->control = nir_selection_control_dont_flatten;
   nir_def *fast = opaque && transparent
                      ? nir_bcsel(&b, clear, nir_imm_int(&b, 0), packed)
                   : opaque ? packed
                            : nir_imm_int(&b, 0);
   nir_intrinsic_instr *store =
      nir_intrinsic_instr_create(nir, nir_intrinsic_store_output);
   store->num_components = e.store->num_components;
   nir_intrinsic_copy_const_indices(store, e.store);
   store->src[0] = nir_src_for_ssa(fast);
   store->src[1] =
      nir_src_for_ssa(nir_imm_int(&b, nir_src_as_uint(e.store->src[1])));
   nir_builder_instr_insert(&b, &store->instr);
   nir_push_else(&b, guard);
   while (tail) {
      nir_instr *next = nir_instr_next(tail);
      nir_instr_move(b.cursor, tail);
      b.cursor = nir_after_instr(tail);
      tail = next;
   }
   nir_pop_if(&b, guard);
   return nir_progress(true, impl, nir_metadata_none);
}
