// Lunar Lander 3D — 6DOF lunar landing with discrete thrusters.
// Actions: 0 noop, 1 main engine, 2/3 pitch about body x (fwd/back tilt),
// 4/5 roll about body z (lateral tilt), 6/7 lateral thrusters. Yaw is free:
// the pad is circular, so only the up vector has to be lined up.
// The physics core below is shared: the CPU env (this header) and the GPU
// batch kernels (lunar_lander_3d.cu) compile the same functions.
// Keep it C99 + <math.h> only, no raymath (its float3 clashes with CUDA).
#pragma once

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef __CUDACC__
#define LL_HD static __host__ __device__
#else
#define LL_HD static
#endif

// The GPU backend passes its own obs_t (bf16) in before including this file.
#ifndef LL_OBS_T_DEFINED
typedef float obs_t;
#endif
#include "pufferenv.h"
#include "rlgl.h"

#define OBS_SIZE 18
#define NUM_ATNS 1
#define LL_ACTIONS 8
#define ACT_SIZES {LL_ACTIONS}

#define LL_NOOP 0
#define LL_MAIN 1
#define LL_PITCH_POS 2
#define LL_PITCH_NEG 3
#define LL_ROLL_POS 4
#define LL_ROLL_NEG 5
#define LL_SIDE_POS 6
#define LL_SIDE_NEG 7

#define LL_PI 3.14159265358979323846f
#define LL_LEGS 4
#define LL_LEG_X 0.66f       // leg offset along body x and z (square footprint)
#define LL_LEG_Y (-1.15f)    // leg tip below body center
#define LL_HULL_Y 0.45f      // hull half height: touching ground below this
#define LL_TIP_TILT 1.1f     // tipped over (rad)
#define LL_WIN_W 1280
#define LL_WIN_H 800

// All tunables come from the [env] section (see config/lunar_lander_3d.ini).
typedef struct Lunar3dConfig {
    float gravity;
    float main_thrust;
    float side_thrust;
    float torque;
    float inertia;
    float angular_drag;
    float ground_friction;
    float fuel_max;
    float fuel_main;
    float fuel_side;
    float fuel_rcs;
    float dt;
    float pad_radius;
    float dist_scale;
    float vel_scale;
    float land_speed;
    float land_lateral;
    float land_tilt;
    float land_spin;
    float start_alt_min;
    float start_alt_max;
    float start_spread;
    float start_speed;
    float start_tilt;
    float reward_shaping;
    float reward_contact;
    float reward_fuel;
    float reward_rate;
    float reward_crash;
    float reward_land;
    float reward_soft;
    float reward_fuel_bonus;
    float reward_timeout;
    int substeps;
    int max_steps;
    int world_size;
    int ceiling;
    int spawn_on_pad;
} Lunar3dConfig;

typedef struct Lunar3dState {
    float px, py, pz;
    float vx, vy, vz;
    float qw, qx, qy, qz;   // world <- body
    float wx, wy, wz;       // world frame
    float fuel;
    float ret;
    float prev_phi;
    float impact;          // |vy| at first footpad contact
    float impact_h;        // horizontal speed at first footpad contact
    int legs;
    int steps;
    int outcome;            // 0 running, 1 landed, 2 crashed, 3 timeout
    int last_outcome;
    int last_steps;
    int act;
    unsigned int rng;
} Lunar3dState;

struct Log {
    float perf;
    float score;
    float episode_return;
    float episode_length;
    float landed;
    float crashed;
    float n;
};

struct Env {
    Log log;
    Agent agents[1];
    Lunar3dState st;
    unsigned int rng;
    int num_agents;
    int tag;
    int boundary_reached;
};

LL_HD float ll_clamp(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

LL_HD unsigned int ll_rand(unsigned int* s) {
    unsigned int x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

LL_HD float ll_randf(unsigned int* s) {
    return (float)(ll_rand(s) >> 8) * (1.0f / 16777216.0f);
}

// Rotate v by q (v' = v + 2w(q x v) + 2q x (q x v)).
LL_HD void ll_rot(float qw, float qx, float qy, float qz,
        float x, float y, float z, float* ox, float* oy, float* oz) {
    float tx = 2.0f * (qy * z - qz * y);
    float ty = 2.0f * (qz * x - qx * z);
    float tz = 2.0f * (qx * y - qy * x);
    *ox = x + qw * tx + (qy * tz - qz * ty);
    *oy = y + qw * ty + (qz * tx - qx * tz);
    *oz = z + qw * tz + (qx * ty - qy * tx);
}

LL_HD void ll_qmul(float aw, float ax, float ay, float az,
        float bw, float bx, float by, float bz,
        float* ow, float* ox, float* oy, float* oz) {
    *ow = aw * bw - ax * bx - ay * by - az * bz;
    *ox = aw * bx + ax * bw + ay * bz - az * by;
    *oy = aw * by - ax * bz + ay * bw + az * bx;
    *oz = aw * bz + ax * by - ay * bx + az * bw;
}

#ifdef LL_OBS_BF16
LL_HD void ll_store(obs_t* o, int i, float v) {
    o[i] = __float2bfloat16(v);
}
#else
LL_HD void ll_store(obs_t* o, int i, float v) {
    o[i] = v;
}
#endif

// Leg tips in body frame: square footprint, all four must touch to land.
LL_HD void ll_leg(int l, float* x, float* z) {
    *x = (l == 0 || l == 2) ? LL_LEG_X : -LL_LEG_X;
    *z = (l < 2) ? LL_LEG_X : -LL_LEG_X;
}

// Regolith heightfield. Value noise + crater bowls, no libm: the CPU env, the
// GPU kernels and the render mesh all evaluate the same function bit for bit.
#define LL_TERRAIN_CRATERS 9
#define LL_SITE_INNER 6.0f     // graded flat area around the pad (m)
#define LL_SITE_OUTER 22.0f

LL_HD float ll_hash(int x, int z) {
    unsigned int h = (unsigned int)x * 374761393u + (unsigned int)z * 668265263u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= h >> 16;
    return (float)(h & 0xFFFFFFu) * (1.0f / 8388608.0f) - 1.0f;
}

LL_HD float ll_noise(float x, float z, float scale, float off) {
    float fx = x / scale + off;
    float fz = z / scale + off * 0.7f;
    float ix = floorf(fx), iz = floorf(fz);
    float tx = fx - ix, tz = fz - iz;
    float sx = tx * tx * (3.0f - 2.0f * tx);
    float sz = tz * tz * (3.0f - 2.0f * tz);
    float a = ll_hash((int)ix, (int)iz);
    float b = ll_hash((int)ix + 1, (int)iz);
    float c = ll_hash((int)ix, (int)iz + 1);
    float d = ll_hash((int)ix + 1, (int)iz + 1);
    float ab = a + (b - a) * sx;
    float cd = c + (d - c) * sx;
    return ab + (cd - ab) * sz;
}

// Crater parameters from the index: deterministic, no tables to sync.
LL_HD void ll_crater(int i, float* cx, float* cz, float* rad, float* depth) {
    unsigned int seed = 2654435761u * (unsigned int)(i + 3);
    seed = seed * 1664525u + 1013904223u;
    *cx = ((float)((seed >> 8) & 0xFFFF) * (1.0f / 65535.0f) - 0.5f) * 190.0f;
    seed = seed * 1664525u + 1013904223u;
    *cz = ((float)((seed >> 8) & 0xFFFF) * (1.0f / 65535.0f) - 0.5f) * 190.0f;
    seed = seed * 1664525u + 1013904223u;
    *rad = 5.0f + (float)((seed >> 8) & 0xFFFF) * (1.0f / 65535.0f) * 16.0f;
    seed = seed * 1664525u + 1013904223u;
    *depth = 0.5f + (float)((seed >> 8) & 0xFFFF) * (1.0f / 65535.0f) * 2.2f;
}

LL_HD float ll_terrain(float x, float z) {
    float h = 1.9f * ll_noise(x, z, 78.0f, 0.0f)
        + 0.85f * ll_noise(x, z, 31.0f, 3.7f)
        + 0.32f * ll_noise(x, z, 13.0f, 7.1f);
    for (int i = 0; i < LL_TERRAIN_CRATERS; i++) {
        float cx, cz, rad, depth;
        ll_crater(i, &cx, &cz, &rad, &depth);
        float dx = x - cx, dz = z - cz;
        float r = sqrtf(dx * dx + dz * dz) / rad;
        if (r > 2.0f) {
            continue;
        }
        if (r < 1.0f) {
            h -= depth * (1.0f - r * r);            // bowl
        }
        float rim = (r - 1.0f) * 4.5f;              // raised rim
        h += depth * 0.42f / (1.0f + rim * rim);
    }
    // Graded landing site: dead flat where touchdowns count.
    float site = sqrtf(x * x + z * z);
    float t = ll_clamp((site - LL_SITE_INNER) / (LL_SITE_OUTER - LL_SITE_INNER),
        0.0f, 1.0f);
    return h * (t * t * (3.0f - 2.0f * t));
}

LL_HD int ll_nlegs(int legs) {
    return (legs & 1) + ((legs >> 1) & 1);
}

LL_HD float ll_tilt(const Lunar3dState* s) {
    float upy = 1.0f - 2.0f * (s->qx * s->qx + s->qz * s->qz);
    return acosf(ll_clamp(upy, -1.0f, 1.0f));
}

LL_HD float ll_speed(const Lunar3dState* s) {
    return sqrtf(s->vx * s->vx + s->vy * s->vy + s->vz * s->vz);
}

LL_HD float ll_spin(const Lunar3dState* s) {
    return sqrtf(s->wx * s->wx + s->wy * s->wy + s->wz * s->wz);
}

// Potential shaping: 0 far from a soft landing, -1 there. Pad is the origin.
LL_HD float ll_potential(const Lunar3dState* s, const Lunar3dConfig* c) {
    float horiz = sqrtf(s->px * s->px + s->pz * s->pz);
    float dist = sqrtf(horiz * horiz + s->py * s->py) / c->dist_scale;
    float speed = ll_speed(s) / c->vel_scale;
    float tilt = ll_tilt(s) / (LL_PI / 2.0f);
    float spin = ll_spin(s) / 3.0f;
    return -(0.45f * fminf(dist, 2.0f)
        + 0.35f * fminf(speed, 2.0f)
        + 0.15f * fminf(tilt, 1.0f) + 0.05f * fminf(spin, 2.0f));
}

LL_HD void ll_reset(Lunar3dState* s, const Lunar3dConfig* c) {
    float rad = c->start_spread * sqrtf(ll_randf(&s->rng));
    float ang = 2.0f * LL_PI * ll_randf(&s->rng);
    float alt = c->start_alt_min
        + (c->start_alt_max - c->start_alt_min) * ll_randf(&s->rng);
    s->px = c->spawn_on_pad ? 0.0f : rad * cosf(ang);
    s->pz = c->spawn_on_pad ? 0.0f : rad * sinf(ang);
    s->py = alt;
    s->vx = (2.0f * ll_randf(&s->rng) - 1.0f) * c->start_speed;
    s->vy = -ll_randf(&s->rng) * c->start_speed;
    s->vz = (2.0f * ll_randf(&s->rng) - 1.0f) * c->start_speed;
    s->wx = (2.0f * ll_randf(&s->rng) - 1.0f) * 0.2f;
    s->wy = (2.0f * ll_randf(&s->rng) - 1.0f) * 0.2f;
    s->wz = (2.0f * ll_randf(&s->rng) - 1.0f) * 0.2f;
    // Upright with random heading and a small random tilt.
    float hy = 0.5f * (2.0f * ll_randf(&s->rng) - 1.0f) * LL_PI;
    float hx = 0.5f * (2.0f * ll_randf(&s->rng) - 1.0f) * c->start_tilt;
    float hz = 0.5f * (2.0f * ll_randf(&s->rng) - 1.0f) * c->start_tilt;
    float qw, qx, qy, qz;
    ll_qmul(cosf(hy), 0.0f, sinf(hy), 0.0f, cosf(hx), sinf(hx), 0.0f, 0.0f,
        &qw, &qx, &qy, &qz);
    ll_qmul(qw, qx, qy, qz, cosf(hz), 0.0f, 0.0f, sinf(hz),
        &s->qw, &s->qx, &s->qy, &s->qz);
    s->fuel = c->fuel_max;
    s->ret = 0.0f;
    s->impact = 0.0f;
    s->impact_h = 0.0f;
    s->legs = 0;
    s->steps = 0;
    s->outcome = 0;
    s->act = LL_NOOP;
    s->prev_phi = ll_potential(s, c);
}

LL_HD void ll_observe(const Lunar3dState* s, const Lunar3dConfig* c,
        obs_t* o) {
    ll_store(o, 0, s->px * 0.1f);
    ll_store(o, 1, s->py * 0.1f);
    ll_store(o, 2, s->pz * 0.1f);
    ll_store(o, 3, s->vx * 0.25f);
    ll_store(o, 4, s->vy * 0.25f);
    ll_store(o, 5, s->vz * 0.25f);
    ll_store(o, 6, s->qx);
    ll_store(o, 7, s->qy);
    ll_store(o, 8, s->qz);
    ll_store(o, 9, s->qw);
    ll_store(o, 10, s->wx * 0.33f);
    ll_store(o, 11, s->wy * 0.33f);
    ll_store(o, 12, s->wz * 0.33f);
    for (int l = 0; l < LL_LEGS; l++) {
        ll_store(o, 13 + l, (s->legs >> l) & 1 ? 1.0f : 0.0f);
    }
    ll_store(o, 13 + LL_LEGS, s->fuel / c->fuel_max);
}

// Sequential-impulse legs: normal impulses at the contact points give the
// landing stop plus the torque that rocks the lander onto its second leg.
#define LL_CONTACT_ITERS 4

LL_HD void ll_contact(Lunar3dState* s, const Lunar3dConfig* c) {
    float rx[LL_LEGS], ry[LL_LEGS], rz[LL_LEGS], pen[LL_LEGS];
    int hit[LL_LEGS];
    float pen_max = 0.0f;
    s->legs = 0;
    for (int l = 0; l < LL_LEGS; l++) {
        float lx, lz;
        ll_leg(l, &lx, &lz);
        ll_rot(s->qw, s->qx, s->qy, s->qz, lx, LL_LEG_Y, lz,
            &rx[l], &ry[l], &rz[l]);
        float gh = ll_terrain(s->px + rx[l], s->pz + rz[l]);
        pen[l] = gh - (s->py + ry[l]);
        hit[l] = pen[l] > 0.0f;
        if (!hit[l]) {
            continue;
        }
        if (s->impact == 0.0f) {
            // NASA LM touchdown envelope: vertical and horizontal speed at
            // first footpad contact, attitude and rate limits checked after.
            s->impact = fabsf(s->vy) + 1e-6f;
            s->impact_h = sqrtf(s->vx * s->vx + s->vz * s->vz) + 1e-6f;
        }
        s->legs |= 1 << l;
        if (pen[l] > pen_max) {
            pen_max = pen[l];
        }
    }
    if (!s->legs) {
        return;
    }
    // Push the deepest leg back to the surface, then kill the closing velocity.
    s->py += pen_max;
    for (int it = 0; it < LL_CONTACT_ITERS; it++) {
        for (int l = 0; l < LL_LEGS; l++) {
            if (!hit[l]) {
                continue;
            }
            // Contact-normal velocity (0,1,0) . (v + w x r).
            float vn = s->vy + (s->wz * rx[l] - s->wx * rz[l]);
            if (vn >= 0.0f) {
                continue;
            }
            float keff = 1.0f
                + (rx[l] * rx[l] + rz[l] * rz[l]) / c->inertia;
            float j = -vn / keff;
            s->vy += j;
            s->wx -= rz[l] * j / c->inertia;
            s->wz += rx[l] * j / c->inertia;
        }
    }
    // Friction: bleed the tangential contact velocity (no friction torque).
    float fr = ll_clamp(c->ground_friction * c->dt, 0.0f, 1.0f);
    for (int l = 0; l < LL_LEGS; l++) {
        if (!hit[l]) {
            continue;
        }
        float cvx = s->vx + (s->wy * rz[l] - s->wz * ry[l]);
        float cvz = s->vz + (s->wx * ry[l] - s->wy * rx[l]);
        s->vx -= cvx * fr;
        s->vz -= cvz * fr;
    }
}

LL_HD void ll_physics(Lunar3dState* s, const Lunar3dConfig* c, int act) {
    float dt = c->dt;
    float upx, upy, upz;
    ll_rot(s->qw, s->qx, s->qy, s->qz, 0.0f, 1.0f, 0.0f, &upx, &upy, &upz);
    float ax = 0.0f, ay = -c->gravity, az = 0.0f;
    float tx = 0.0f, ty = 0.0f, tz = 0.0f;
    int lit = s->fuel > 0.0f;
    if (act == LL_MAIN && lit) {
        ax += upx * c->main_thrust;
        ay += upy * c->main_thrust;
        az += upz * c->main_thrust;
        s->fuel -= c->fuel_main * dt;
    } else if ((act == LL_SIDE_POS || act == LL_SIDE_NEG) && lit) {
        float dx, dy, dz;
        ll_rot(s->qw, s->qx, s->qy, s->qz, 1.0f, 0.0f, 0.0f, &dx, &dy, &dz);
        float sign = act == LL_SIDE_POS ? 1.0f : -1.0f;
        ax += dx * sign * c->side_thrust;
        ay += dy * sign * c->side_thrust;
        az += dz * sign * c->side_thrust;
        s->fuel -= c->fuel_side * dt;
    } else if (act >= LL_PITCH_POS && act <= LL_ROLL_NEG && lit) {
        // Pitch tilts the up vector toward body z, roll tilts it toward -body x:
        // two axes are enough to stand the lander back up.
        float dx, dy, dz;
        if (act <= LL_PITCH_NEG) {
            ll_rot(s->qw, s->qx, s->qy, s->qz, 1.0f, 0.0f, 0.0f, &dx, &dy, &dz);
        } else {
            ll_rot(s->qw, s->qx, s->qy, s->qz, 0.0f, 0.0f, 1.0f, &dx, &dy, &dz);
        }
        float sign = (act == LL_PITCH_POS || act == LL_ROLL_POS) ? 1.0f : -1.0f;
        tx += dx * sign * c->torque;
        ty += dy * sign * c->torque;
        tz += dz * sign * c->torque;
        s->fuel -= c->fuel_rcs * dt;
    }
    if (s->fuel < 0.0f) {
        s->fuel = 0.0f;
    }

    s->vx += ax * dt;
    s->vy += ay * dt;
    s->vz += az * dt;
    s->px += s->vx * dt;
    s->py += s->vy * dt;
    s->pz += s->vz * dt;

    float damp = 1.0f - c->angular_drag * dt;
    s->wx = (s->wx + tx * dt) * damp;
    s->wy = (s->wy + ty * dt) * damp;
    s->wz = (s->wz + tz * dt) * damp;

    // q += 0.5 * dt * (0, w) x q, then renormalize.
    float hw = -0.5f * dt * (s->wx * s->qx + s->wy * s->qy + s->wz * s->qz);
    float hx = 0.5f * dt * (s->qw * s->wx + s->wy * s->qz - s->wz * s->qy);
    float hy = 0.5f * dt * (s->qw * s->wy + s->wz * s->qx - s->wx * s->qz);
    float hz = 0.5f * dt * (s->qw * s->wz + s->wx * s->qy - s->wy * s->qx);
    float qw = s->qw + hw, qx = s->qx + hx;
    float qy = s->qy + hy, qz = s->qz + hz;
    float inv = 1.0f / sqrtf(qw * qw + qx * qx + qy * qy + qz * qz);
    s->qw = qw * inv;
    s->qx = qx * inv;
    s->qy = qy * inv;
    s->qz = qz * inv;

    ll_contact(s, c);
}

LL_HD void ll_step_env(Lunar3dState* s, Log* log,
        const Lunar3dConfig* c, int act, obs_t* obs,
        float* reward, float* terminal) {
    s->act = act;
    float fuel0 = s->fuel;
    for (int k = 0; k < c->substeps; k++) {
        ll_physics(s, c, act);
    }
    s->steps += 1;

    float phi = ll_potential(s, c);
    float r = c->reward_shaping * (phi - s->prev_phi);
    s->prev_phi = phi;
    r -= c->reward_contact * (float)ll_nlegs(s->legs);
    r -= c->reward_fuel * (fuel0 - s->fuel);
    // Descent-rate cost below ~14 m. Potential shaping only rewards *changes*
    // in speed, so a steady fast approach was free; this is a level penalty.
    float near = ll_clamp((14.0f - s->py) / 12.0f, 0.0f, 1.0f);
    r -= c->reward_rate * near * fmaxf(0.0f, ll_speed(s) - c->land_speed);

    float horiz = sqrtf(s->px * s->px + s->pz * s->pz);
    float tilt = ll_tilt(s);
    int both = s->legs == (1 << LL_LEGS) - 1;
    if (s->py < ll_terrain(s->px, s->pz) + LL_HULL_Y
            || horiz > (float)c->world_size
            || s->py > (float)c->ceiling || tilt > LL_TIP_TILT) {
        s->outcome = 2;
    } else if (s->legs) {
        if (horiz > c->pad_radius || s->impact > c->land_speed
                || s->impact_h > c->land_lateral) {
            s->outcome = 2;
        } else if (both && tilt < c->land_tilt
                && fabsf(s->vy) < c->land_speed
                && ll_spin(s) < c->land_spin) {
            s->outcome = 1;
        }
    }
    if (s->outcome == 0 && s->steps >= c->max_steps) {
        s->outcome = 3;
    }
    if (s->outcome == 1) {
        // Gentleness and leftover fuel are what separate a good landing.
        r += c->reward_land + c->reward_fuel_bonus * (s->fuel / c->fuel_max)
            + c->reward_soft * ll_clamp(1.0f - s->impact / c->land_speed,
                0.0f, 1.0f);
    } else if (s->outcome == 2) {
        r += c->reward_crash;
    } else if (s->outcome == 3) {
        r += c->reward_timeout;
    }
    s->ret += r;
    *reward = r;
    *terminal = 0.0f;
    if (s->outcome != 0) {
        *terminal = 1.0f;
        log->perf += s->outcome == 1 ? 1.0f : 0.0f;
        log->score += s->outcome == 1 ? 100.0f : 0.0f;
        log->landed += s->outcome == 1 ? 1.0f : 0.0f;
        log->crashed += s->outcome == 2 ? 1.0f : 0.0f;
        log->episode_return += s->ret;
        log->episode_length += (float)s->steps;
        log->n += 1.0f;
        s->last_outcome = s->outcome;
        s->last_steps = s->steps;
        ll_reset(s, c);
    }
    ll_observe(s, c, obs);
}

static inline float ll_opt(Dict* kw, const char* key, float fallback) {
    DictItem* item = dict_find(kw, key);
    return item ? (float)item->value : fallback;
}

// Every knob is optional so the [env] section stays readable.
static inline void ll_config(Lunar3dConfig* c, Dict* kw) {
    c->gravity = ll_opt(kw, "gravity", 1.62f);
    c->main_thrust = ll_opt(kw, "main_thrust", 3.2f);
    c->side_thrust = ll_opt(kw, "side_thrust", 1.4f);
    c->torque = ll_opt(kw, "torque", 3.2f);
    c->inertia = ll_opt(kw, "inertia", 0.27f);
    c->angular_drag = ll_opt(kw, "angular_drag", 0.6f);
    c->ground_friction = ll_opt(kw, "ground_friction", 8.0f);
    c->fuel_max = ll_opt(kw, "fuel_max", 60.0f);
    c->fuel_main = ll_opt(kw, "fuel_main", 4.0f);
    c->fuel_side = ll_opt(kw, "fuel_side", 2.0f);
    c->fuel_rcs = ll_opt(kw, "fuel_rcs", 0.6f);
    c->dt = ll_opt(kw, "dt", 1.0f / 60.0f);
    c->pad_radius = ll_opt(kw, "pad_radius", 4.0f);
    c->dist_scale = ll_opt(kw, "dist_scale", 20.0f);
    c->vel_scale = ll_opt(kw, "vel_scale", 4.0f);
    c->land_speed = ll_opt(kw, "land_speed", 0.7f);
    c->land_lateral = ll_opt(kw, "land_lateral", 1.0f);
    c->land_tilt = ll_opt(kw, "land_tilt", 0.10f);
    c->land_spin = ll_opt(kw, "land_spin", 0.15f);
    c->start_alt_min = ll_opt(kw, "start_alt_min", 16.0f);
    c->start_alt_max = ll_opt(kw, "start_alt_max", 26.0f);
    c->start_spread = ll_opt(kw, "start_spread", 7.0f);
    c->start_speed = ll_opt(kw, "start_speed", 0.8f);
    c->start_tilt = ll_opt(kw, "start_tilt", 0.12f);
    c->reward_shaping = ll_opt(kw, "reward_shaping", 1.0f);
    c->reward_contact = ll_opt(kw, "reward_contact", 0.01f);
    c->reward_fuel = ll_opt(kw, "reward_fuel", 0.02f);
    c->reward_rate = ll_opt(kw, "reward_rate", 0.03f);
    c->reward_crash = ll_opt(kw, "reward_crash", -10.0f);
    c->reward_land = ll_opt(kw, "reward_land", 10.0f);
    c->reward_soft = ll_opt(kw, "reward_soft", 4.0f);
    c->reward_fuel_bonus = ll_opt(kw, "reward_fuel_bonus", 5.0f);
    c->reward_timeout = ll_opt(kw, "reward_timeout", -3.0f);
    c->substeps = (int)ll_opt(kw, "substeps", 2.0f);
    c->max_steps = (int)ll_opt(kw, "max_steps", 900.0f);
    c->world_size = (int)ll_opt(kw, "world_size", 90.0f);
    c->ceiling = (int)ll_opt(kw, "ceiling", 120.0f);
    c->spawn_on_pad = (int)ll_opt(kw, "spawn_on_pad", 0.0f);
    if (c->substeps < 1) {
        c->substeps = 1;
    }
    if (c->fuel_max <= 0.0f) {
        c->fuel_max = 1.0f;
    }
}

#define LL_ROCKS 130
#define LL_STARS 260
#define LL_MESH_N 181          // terrain mesh vertices per side
#define LL_MESH_SPAN 520.0f    // meters across

typedef struct Lunar3dClient {
    Camera3D cam;
    Vector2 last_mouse;
    Vector3 rock[LL_ROCKS];        // x, radius, z
    Vector3 star[LL_STARS];
    Mesh mesh;
    Material material;
    float yaw;
    float pitch;
    float zoom;
    float msg_timer;
    int have_cam;
    int dragging;
    int reset_requested;
    int seen_steps;
    int seen_outcome;
} Lunar3dClient;

// Regolith mesh: same ll_terrain() the physics contacts, shaded by sun angle.
static void ll_terrain_mesh(Lunar3dClient* cli) {
    int n = LL_MESH_N;
    float step = LL_MESH_SPAN / (float)(n - 1);
    float half = LL_MESH_SPAN * 0.5f;
    Mesh* m = &cli->mesh;
    *m = (Mesh){0};
    m->vertexCount = n * n;
    m->triangleCount = (n - 1) * (n - 1) * 2;
    m->vertices = (float*)MemAlloc((size_t)m->vertexCount * 3 * sizeof(float));
    m->normals = (float*)MemAlloc((size_t)m->vertexCount * 3 * sizeof(float));
    m->colors = (unsigned char*)MemAlloc((size_t)m->vertexCount * 4);
    m->indices = (unsigned short*)MemAlloc(
        (size_t)m->triangleCount * 3 * sizeof(unsigned short));
    // Sun low over the horizon, so the relief reads.
    float sunx = 0.55f, suny = 0.62f, sunz = -0.56f;
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < n; i++) {
            int v = j * n + i;
            float x = -half + (float)i * step;
            float z = -half + (float)j * step;
            float y = ll_terrain(x, z);
            m->vertices[v * 3 + 0] = x;
            m->vertices[v * 3 + 1] = y;
            m->vertices[v * 3 + 2] = z;
            float dx = (ll_terrain(x + step, z) - ll_terrain(x - step, z))
                / (2.0f * step);
            float dz = (ll_terrain(x, z + step) - ll_terrain(x, z - step))
                / (2.0f * step);
            float nx = -dx, ny = 1.0f, nz = -dz;
            float inv = 1.0f / sqrtf(nx * nx + ny * ny + nz * nz);
            nx *= inv;
            ny *= inv;
            nz *= inv;
            m->normals[v * 3 + 0] = nx;
            m->normals[v * 3 + 1] = ny;
            m->normals[v * 3 + 2] = nz;
            float lambert = nx * sunx + ny * suny + nz * sunz;
            lambert = ll_clamp(lambert, 0.0f, 1.0f);
            float shade = 0.34f + 0.78f * lambert;
            float grain = 1.0f + 0.10f * ll_hash(i * 7 + 3, j * 13 + 5);
            int r = (int)(118.0f * shade * grain);
            int g = (int)(114.0f * shade * grain);
            int b = (int)(108.0f * shade * grain);
            m->colors[v * 4 + 0] = (unsigned char)ll_clamp(r, 0.0f, 255.0f);
            m->colors[v * 4 + 1] = (unsigned char)ll_clamp(g, 0.0f, 255.0f);
            m->colors[v * 4 + 2] = (unsigned char)ll_clamp(b, 0.0f, 255.0f);
            m->colors[v * 4 + 3] = 255;
        }
    }
    int t = 0;
    for (int j = 0; j < n - 1; j++) {
        for (int i = 0; i < n - 1; i++) {
            unsigned short a = (unsigned short)(j * n + i);
            unsigned short b = (unsigned short)(j * n + i + 1);
            unsigned short c = (unsigned short)((j + 1) * n + i);
            unsigned short d = (unsigned short)((j + 1) * n + i + 1);
            m->indices[t++] = a;
            m->indices[t++] = c;
            m->indices[t++] = b;
            m->indices[t++] = b;
            m->indices[t++] = c;
            m->indices[t++] = d;
        }
    }
    UploadMesh(m, false);
    cli->material = LoadMaterialDefault();
}

// Deterministic scatter: rocks sit on the surface, stars on the sky dome.
static void ll_surface(Lunar3dClient* cli) {
    unsigned int seed = 20250720u;
    for (int i = 0; i < LL_ROCKS; i++) {
        seed = seed * 1664525u + 1013904223u;
        float ax = (float)((seed >> 8) & 0xFFFF) / 65535.0f;
        seed = seed * 1664525u + 1013904223u;
        float az = (float)((seed >> 8) & 0xFFFF) / 65535.0f;
        seed = seed * 1664525u + 1013904223u;
        float ar = (float)((seed >> 8) & 0xFFFF) / 65535.0f;
        float x = (ax * 2.0f - 1.0f) * 120.0f;
        float z = (az * 2.0f - 1.0f) * 120.0f;
        if (x * x + z * z < 81.0f) {
            x += x < 0.0f ? -24.0f : 24.0f;
        }
        cli->rock[i] = (Vector3){x, 0.2f + ar * 0.9f, z};
    }
    for (int i = 0; i < LL_STARS; i++) {
        seed = seed * 1664525u + 1013904223u;
        float ax = (float)((seed >> 8) & 0xFFFF) / 65535.0f;
        seed = seed * 1664525u + 1013904223u;
        float az = (float)((seed >> 8) & 0xFFFF) / 65535.0f;
        seed = seed * 1664525u + 1013904223u;
        float ar = (float)((seed >> 8) & 0xFFFF) / 65535.0f;
        float theta = ax * 2.0f * LL_PI;
        float phi = 0.10f + az * 0.95f;
        float d = 320.0f;
        cli->star[i] = (Vector3){
            d * cosf(phi) * cosf(theta),
            d * sinf(phi),
            d * cosf(phi) * sinf(theta),
        };
        if (ar > 0.93f) {
            cli->star[i].x *= 0.2f;
            cli->star[i].z *= 0.2f;
        }
    }
    ll_terrain_mesh(cli);
}

static void ll_draw_lander(const Lunar3dState* s) {
    float qw = ll_clamp(s->qw, -1.0f, 1.0f);
    float angle = 2.0f * acosf(qw) * RAD2DEG;
    float sn = sqrtf(fmaxf(0.0f, 1.0f - qw * qw));
    Vector3 axis = sn < 1e-5f ? (Vector3){1.0f, 0.0f, 0.0f}
        : (Vector3){s->qx / sn, s->qy / sn, s->qz / sn};

    rlPushMatrix();
    rlTranslatef(s->px, s->py, s->pz);
    rlRotatef(angle, axis.x, axis.y, axis.z);

    DrawCubeV((Vector3){0.0f, 0.0f, 0.0f}, (Vector3){1.7f, 0.9f, 1.7f},
        (Color){205, 210, 215, 255});
    DrawCubeWiresV((Vector3){0.0f, 0.0f, 0.0f}, (Vector3){1.7f, 0.9f, 1.7f},
        (Color){120, 130, 140, 255});
    DrawCubeV((Vector3){0.0f, 0.58f, 0.0f}, (Vector3){0.55f, 0.3f, 0.55f},
        (Color){0, 187, 187, 255});
    DrawCylinderEx((Vector3){0.0f, -0.45f, 0.0f}, (Vector3){0.0f, -0.78f, 0.0f},
        0.2f, 0.38f, 12, (Color){80, 85, 92, 255});
    if (s->act == LL_MAIN && s->fuel > 0.0f) {
        float f = 0.85f + 0.2f * sinf((float)GetTime() * 45.0f);
        DrawCylinderEx((Vector3){0.0f, -0.78f, 0.0f},
            (Vector3){0.0f, -1.6f - 1.4f * f, 0.0f}, 0.36f, 0.02f, 12,
            (Color){255, 150, 40, 190});
        DrawCylinderEx((Vector3){0.0f, -0.78f, 0.0f},
            (Vector3){0.0f, -1.1f - 0.7f * f, 0.0f}, 0.2f, 0.02f, 10,
            (Color){255, 240, 190, 220});
    }
    // Four cantilever legs, like the LM: strut from the hull corner to the pad.
    for (int l = 0; l < LL_LEGS; l++) {
        float lx, lz;
        ll_leg(l, &lx, &lz);
        DrawCylinderEx((Vector3){lx * 0.62f, -0.3f, lz * 0.62f},
            (Vector3){lx, -1.11f, lz}, 0.055f, 0.055f, 6,
            (Color){152, 158, 164, 255});
        DrawCylinder((Vector3){lx, LL_LEG_Y + 0.03f, lz}, 0.17f, 0.17f,
            0.06f, 10, (Color){96, 102, 110, 255});
    }
    if (s->fuel > 0.0f) {
        for (int l = 0; l < LL_LEGS; l++) {
            int side = l == 0 ? LL_SIDE_POS : LL_SIDE_NEG;
            if (s->act != side) {
                continue;
            }
            float sx = l == 0 ? -0.95f : 0.95f;
            float ex = l == 0 ? -1.9f : 1.9f;
            DrawCylinderEx((Vector3){sx, 0.0f, 0.0f}, (Vector3){ex, 0.0f, 0.0f},
                0.1f, 0.01f, 8, (Color){255, 170, 60, 200});
        }
    }
    rlPopMatrix();
}

// Shared 3D scene: ground, pad, chase camera, HUD.
static void ll_draw(Lunar3dClient* cli, Lunar3dState* s, Lunar3dConfig* c) {
    if (!cli->have_cam) {
        cli->yaw = 0.9f;
        cli->pitch = 0.28f;
        cli->zoom = 1.0f;
        ll_surface(cli);
        cli->have_cam = 1;
    }
    if (IsKeyDown(KEY_ESCAPE)) {
        exit(0);
    }
    if (IsKeyPressed(KEY_TAB)) {
        ToggleFullscreen();
    }
    if (IsKeyPressed(KEY_R)) {
        cli->reset_requested = 1;
    }
    Vector2 mouse = GetMousePosition();
    if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
        cli->dragging = 1;
    } else if (IsMouseButtonReleased(MOUSE_BUTTON_LEFT)) {
        cli->dragging = 0;
    }
    if (cli->dragging) {
        cli->yaw -= (mouse.x - cli->last_mouse.x) * 0.005f;
        cli->pitch = ll_clamp(
            cli->pitch + (mouse.y - cli->last_mouse.y) * 0.004f, -0.1f, 1.4f);
    }
    cli->last_mouse = mouse;
    float wheel = GetMouseWheelMove();
    if (wheel != 0.0f) {
        cli->zoom = ll_clamp(cli->zoom * (1.0f - 0.08f * wheel), 0.25f, 4.0f);
    }

    // Pull back with altitude so pad and lander stay in frame together.
    float dist = ll_clamp(15.0f + s->py * 1.05f, 15.0f, 110.0f) * cli->zoom;
    float cp = cosf(cli->pitch);
    Vector3 focus = {s->px * 0.45f, s->py * 0.5f + 1.5f, s->pz * 0.45f};
    cli->cam.position = (Vector3){
        focus.x + dist * cp * cosf(cli->yaw),
        focus.y + dist * sinf(cli->pitch),
        focus.z + dist * cp * sinf(cli->yaw),
    };
    cli->cam.target = focus;
    cli->cam.up = (Vector3){0.0f, 1.0f, 0.0f};
    cli->cam.fovy = 45.0f;
    cli->cam.projection = CAMERA_PERSPECTIVE;

    if (s->last_steps != cli->seen_steps && s->last_outcome != 0) {
        cli->seen_steps = s->last_steps;
        cli->seen_outcome = s->last_outcome;
        cli->msg_timer = 3.0f;
    }
    if (cli->msg_timer > 0.0f) {
        cli->msg_timer -= GetFrameTime();
    }

    float alt = s->py > 0.0f ? s->py : 0.0f;
    float speed = ll_speed(s);
    float tilt = ll_tilt(s) * RAD2DEG;
    float horiz = sqrtf(s->px * s->px + s->pz * s->pz);

    BeginDrawing();
    ClearBackground((Color){0, 0, 0, 255});
    BeginMode3D(cli->cam);

    // Stars, and Earth hanging over the horizon.
    for (int i = 0; i < LL_STARS; i++) {
        DrawPoint3D(cli->star[i], (Color){215, 220, 230, 255});
        if (i % 9 == 0) {
            DrawSphereEx(cli->star[i], 1.3f, 3, 4, (Color){240, 244, 255, 255});
        }
    }
    DrawSphereEx((Vector3){-210.0f, 150.0f, 210.0f}, 17.0f, 10, 10,
        (Color){44, 96, 170, 255});
    DrawSphereEx((Vector3){-196.0f, 158.0f, 196.0f}, 8.0f, 8, 8,
        (Color){70, 140, 200, 255});

    // Regolith relief: the same heightfield the footpads touch.
    Matrix identity = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    DrawMesh(cli->mesh, cli->material, identity);
    for (int i = 0; i < LL_ROCKS; i++) {
        Vector3 rk = cli->rock[i];
        float gy = ll_terrain(rk.x, rk.z);
        DrawSphereEx((Vector3){rk.x, gy + rk.y * 0.3f, rk.z}, rk.y, 5, 7,
            (Color){70, 68, 65, 255});
    }

    // Landing pad: built, not natural, so it reads clearly against regolith.
    // Pad top is y = 0: the same level ll_terrain() reports under the footpads.
    DrawCylinder((Vector3){0.0f, -0.06f, 0.0f}, c->pad_radius * 1.14f,
        c->pad_radius * 1.14f, 0.12f, 48, (Color){96, 94, 90, 255});
    DrawCylinder((Vector3){0.0f, -0.05f, 0.0f}, c->pad_radius, c->pad_radius,
        0.1f, 48, (Color){74, 80, 86, 255});
    DrawCylinderWires((Vector3){0.0f, -0.05f, 0.0f}, c->pad_radius,
        c->pad_radius, 0.1f, 48, (Color){140, 250, 250, 255});
    // Touchdown marker: target ring plus a fat X on the pad centre.
    DrawCircle3D((Vector3){0.0f, 0.02f, 0.0f}, c->pad_radius * 0.62f,
        (Vector3){1.0f, 0.0f, 0.0f}, 90.0f, (Color){120, 240, 240, 210});
    for (int d = 0; d < 2; d++) {
        float sgn = d == 0 ? 1.0f : -1.0f;
        DrawCylinderEx((Vector3){-1.7f, 0.03f, -1.7f * sgn},
            (Vector3){1.7f, 0.03f, 1.7f * sgn}, 0.09f, 0.09f, 6,
            (Color){160, 255, 255, 255});
    }
    float gy = ll_terrain(s->px, s->pz);
    DrawCircle3D((Vector3){s->px, gy + 0.16f, s->pz}, 1.5f + alt * 0.05f,
        (Vector3){1.0f, 0.0f, 0.0f}, 90.0f, (Color){0, 0, 0, 130});
    DrawLine3D((Vector3){s->px, gy + 0.17f, s->pz}, (Vector3){s->px, s->py, s->pz},
        (Color){40, 110, 110, 140});
    ll_draw_lander(s);

    EndMode3D();

    DrawText(TextFormat("alt %5.1f m   speed %4.1f m/s   tilt %3.0f deg",
        alt, speed, tilt), 20, 20, 20, RAYWHITE);
    DrawText(TextFormat("pad dist %5.1f m   step %3d/%d   legs %d",
        horiz, s->steps, c->max_steps, ll_nlegs(s->legs)),
        20, 46, 20, LIGHTGRAY);
    DrawRectangle(20, 78, 220, 14, (Color){30, 30, 34, 255});
    DrawRectangle(20, 78, (int)(220.0f * s->fuel / c->fuel_max), 14,
        (Color){0, 187, 187, 255});
    DrawText(TextFormat("fuel %.0f", s->fuel), 252, 76, 18, RAYWHITE);
    if (cli->msg_timer > 0.0f) {
        Color tint = cli->seen_outcome == 1 ? (Color){120, 255, 160, 255}
            : cli->seen_outcome == 2 ? (Color){255, 110, 110, 255}
            : (Color){255, 220, 120, 255};
        const char* msg = cli->seen_outcome == 1 ? "LANDED"
            : cli->seen_outcome == 2 ? "CRASHED" : "OUT OF FUEL/TIME";
        DrawText(msg, LL_WIN_W / 2 - MeasureText(msg, 40) / 2,
            LL_WIN_H - 110, 40, tint);
    }
    DrawText("drag: orbit   wheel: zoom   R: reset   TAB: fullscreen",
        20, LL_WIN_H - 34, 18, (Color){110, 120, 125, 255});
    EndDrawing();
    puf_web_vsync();
}

#if PUF_BACKEND == PUF_CPU
static Lunar3dConfig ll_cfg;
static Lunar3dClient ll_client;

void puf_init(Env* env, Dict* kwargs) {
    ll_config(&ll_cfg, kwargs);
    env->num_agents = 1;
    env->agents[0].policy = 0;
    env->agents[0].action_mask = NULL;
    env->st.rng = env->rng * 2654435761u + 1u;
    ll_reset(&env->st, &ll_cfg);
}

void puf_reset(Env* env) {
    ll_reset(&env->st, &ll_cfg);
    ll_observe(&env->st, &ll_cfg, env->agents[0].observations);
    env->agents[0].rewards[0] = 0.0f;
    env->agents[0].terminals[0] = 0.0f;
}

void puf_step(Env* env) {
    Agent* agent = &env->agents[0];
    int act = (int)agent->actions[0];
    if (act < 0 || act >= LL_ACTIONS) {
        act = LL_NOOP;
    }
    ll_step_env(&env->st, &env->log, &ll_cfg, act, agent->observations,
        &agent->rewards[0], &agent->terminals[0]);
}

void puf_render(Env* env) {
    if (!IsWindowReady()) {
        InitWindow(LL_WIN_W, LL_WIN_H, "PufferLib Lunar Lander 3D");
        SetTargetFPS(60);
    }
    ll_draw(&ll_client, &env->st, &ll_cfg);
    if (ll_client.reset_requested) {
        ll_client.reset_requested = 0;
        puf_reset(env);
    }
}

void puf_close(Env* env) {
    if (IsWindowReady()) {
        CloseWindow();
    }
}

void puf_log(Log* log, Dict* out) {
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "landed", log->landed);
    dict_set(out, "crashed", log->crashed);
    dict_set(out, "n", log->n);
}
#endif
