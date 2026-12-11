// Lunar Lander 3D — GPU batch backend. Same physics as the CPU env: all of it
// lives in lunar_lander_3d.h, this file only runs it over the Env array.
#ifndef PUFFER_LUNAR_LANDER_3D_GPU_CU
#define PUFFER_LUNAR_LANDER_3D_GPU_CU

#define PUF_BACKEND PUF_GPU

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// GPU env obs must match trainer precision: pufferl hands its rollout buffer
// straight in, so bf16 by default and float on --float builds. Pascal and
// Turing have no native bf16, where fp32 is both correct and faster.
#define LL_OBS_T_DEFINED
#ifdef PRECISION_FLOAT
typedef float obs_t;
#else
#define LL_OBS_BF16
typedef __nv_bfloat16 obs_t;
#endif
#include "lunar_lander_3d.h"

#define LL_BLOCK 256

static int ll_grid(int n) {
    return (n + LL_BLOCK - 1) / LL_BLOCK;
}

__device__ Lunar3dConfig d_ll_cfg;

__global__ void ll_reset_kernel(Env* envs, obs_t* obs, float* rewards,
        float* terminals, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    ll_reset(&envs[i].st, &d_ll_cfg);
    rewards[i] = 0.0f;
    terminals[i] = 0.0f;
    ll_observe(&envs[i].st, &d_ll_cfg, obs + (long)i * OBS_SIZE);
}

__global__ void ll_step_kernel(Env* envs, const float* actions, obs_t* obs,
        float* rewards, float* terminals, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    Env* env = &envs[i];
    float reward, terminal;
    int act = (int)actions[(long)i * NUM_ATNS];
    if (act < 0 || act >= LL_ACTIONS) {
        act = LL_NOOP;
    }
    ll_step_env(&env->st, &env->log, &d_ll_cfg, act,
        obs + (long)i * OBS_SIZE, &reward, &terminal);
    rewards[i] = reward;
    terminals[i] = terminal;
}

static struct {
    Env* envs;
    int n;
    obs_t* observations;
    float* actions;
    float* rewards;
    float* terminals;
    cudaStream_t stream;
    Lunar3dConfig cfg;
    Lunar3dClient client;
    int window;
} g_ll;

Env* puf_vec_create(int n, Dict* env_kwargs,
        obs_t* observations, float* actions, float* rewards, float* terminals) {
    ll_config(&g_ll.cfg, env_kwargs);
    cudaMemcpyToSymbol(d_ll_cfg, &g_ll.cfg, sizeof(Lunar3dConfig));

    Env* host_envs = (Env*)calloc(n, sizeof(Env));
    for (int i = 0; i < n; i++) {
        host_envs[i].num_agents = 1;
        host_envs[i].agents[0].policy = 0;
        host_envs[i].rng = (unsigned int)i + 1u;
        host_envs[i].st.rng = host_envs[i].rng * 2654435761u + 1u;
        ll_reset(&host_envs[i].st, &g_ll.cfg);
    }
    Env* envs = NULL;
    cudaMalloc((void**)&envs, n * sizeof(Env));
    cudaMemcpy(envs, host_envs, n * sizeof(Env), cudaMemcpyHostToDevice);
    free(host_envs);

    g_ll.envs = envs;
    g_ll.n = n;
    g_ll.observations = observations;
    g_ll.actions = actions;
    g_ll.rewards = rewards;
    g_ll.terminals = terminals;
    g_ll.stream = 0;
    g_ll.window = 0;
    return envs;
}

void puf_bind_stream(cudaStream_t stream) {
    g_ll.stream = stream;
}

void puf_init(Env* env, Dict*) {
    env->num_agents = 1;
}

void puf_reset(Env* env) {
    ll_reset_kernel<<<ll_grid(g_ll.n), LL_BLOCK>>>(
        g_ll.envs, g_ll.observations, g_ll.rewards, g_ll.terminals, g_ll.n);
}

void puf_step(Env* env) {
    ll_step_kernel<<<ll_grid(g_ll.n), LL_BLOCK, 0, g_ll.stream>>>(
        g_ll.envs, g_ll.actions, g_ll.observations, g_ll.rewards,
        g_ll.terminals, g_ll.n);
}

void puf_close(Env* env) {
    if (g_ll.window && IsWindowReady()) {
        CloseWindow();
    }
    g_ll.window = 0;
    cudaFree(g_ll.envs);
    g_ll.envs = NULL;
}

// D2H env 0 and draw. env is the device batch base.
void puf_render(Env* env) {
    if (!g_ll.envs || g_ll.n < 1) {
        return;
    }
    if (g_ll.stream) {
        cudaStreamSynchronize(g_ll.stream);
    }
    Env host;
    cudaMemcpy(&host, g_ll.envs, sizeof(Env), cudaMemcpyDeviceToHost);
    if (!g_ll.window) {
        InitWindow(LL_WIN_W, LL_WIN_H, "PufferLib Lunar Lander 3D");
        SetTargetFPS(60);
        g_ll.window = 1;
    }
    ll_draw(&g_ll.client, &host.st, &g_ll.cfg);
    if (g_ll.client.reset_requested) {
        g_ll.client.reset_requested = 0;
        ll_reset_kernel<<<ll_grid(g_ll.n), LL_BLOCK>>>(
            g_ll.envs, g_ll.observations, g_ll.rewards, g_ll.terminals, g_ll.n);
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
