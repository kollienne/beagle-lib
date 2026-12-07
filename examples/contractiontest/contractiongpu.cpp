/*
 * contractiongpu.cpp
 *
 * Copyright 2026 Phylogenetic Likelihood Working Group
 * This file is part of BEAGLE.
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 *
 * TEST (BEAGLE_FLAG_PARALLELOPS_CONTRACT): the contraction schedule (libhmsbeagle/ContractionSchedule.h) on an
 * OpenCL GPU with kernelContractPhase (libhmsbeagle/GPU/kernels/kernelsContraction.cu), outside BEAGLE, in single
 * precision with a scale write at every node. For each tree it runs the same partials three ways and checks each
 * against a double-precision CPU reference (root log likelihood, and every internal partials buffer normalized
 * per pattern):
 *
 *   per-op    one launch per operation (the standard GPU path's structure)
 *   levels    one launch per level by height (multigrid's structure; minimum chain 0)
 *   contract  one launch per contraction phase (minimum chain --min-chain, default 8)
 *   lvl-F, contr-F  the levels and contraction schedules in ONE launch of kernelContractFused (groups of
 *             --patterns-per-group patterns walk the phases); F gain = the better per-phase time over the better
 *             one-launch time
 *
 * and reports the minimum wall time per updatePartials over --reps calls (launches queued back to back, one
 * clFinish), for the full post-order traversal and for the path from the deepest tip.
 *
 * Build (macOS):
 *   clang++ -std=c++17 -O2 -I<beagle-lib> examples/contractiontest/contractiongpu.cpp -framework OpenCL \
 *       -o contractiongpu
 *   ./contractiongpu --kernels <beagle-lib>/libhmsbeagle/GPU/kernels/kernelsContraction.cu
 *
 * Options: --n N (repeatable), --patterns P (repeatable), --categories C, --states S (default 4), --reps R,
 * --min-chain K, --min-depth-log-ratio R (default 0; gate compression independently per phase using the remaining
 * dirty-forest depth/log2(node count)), --max-compressions-per-phase-saved R (default 0; gate each compression phase
 * by compressed nodes / active-forest depth saved),
 * --expand 0|1 (default 1), --partial 0|1 (default 0), --seed X. Shapes: --balanced, --pectinate, --random,
 * --biased-random [--bias X (default 1; larger values favor more unequal splits)], --serial.
 */

#define CL_SILENCE_DEPRECATION
#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

#include "libhmsbeagle/ContractionSchedule.h"
#include "trees.h"

namespace {

struct GpuOptions {
    std::vector<int> n, patterns;
    int states = 4;
    int categories = 4;
    int reps = 10;
    int minChain = 8;
    double minDepthLogRatio = 0.0;
    double maxCompressionsPerPhaseSaved = 0.0;
    double bias = 1.0;
    bool expand = true;
    bool partial = false;
    int patternsPerGroup = 4;   // kernelContractFused
    int groupSize = 128;        // kernelContractFused work-items per group
    unsigned seed = 1234;
    std::string kernels = "libhmsbeagle/GPU/kernels/kernelsContraction.cu";
} gGpu;

#define CL_CHECK(x)                                                                                                \
    do {                                                                                                           \
        cl_int e_ = (x);                                                                                           \
        if (e_ != CL_SUCCESS) {                                                                                    \
            fprintf(stderr, "OpenCL error %d at %s:%d: %s\n", e_, __FILE__, __LINE__, #x);                        \
            exit(1);                                                                                               \
        }                                                                                                          \
    } while (0)

struct Gpu {
    cl_device_id device;
    cl_context context;
    cl_command_queue queue;
    cl_kernel kernel, fused;
    std::string name;

    void init(const std::string& kernelFile) {
        cl_platform_id platform;
        CL_CHECK(clGetPlatformIDs(1, &platform, NULL));
        CL_CHECK(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL));
        char buf[256];
        clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(buf), buf, NULL);
        name = buf;
        cl_int err;
        context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
        CL_CHECK(err);
        queue = clCreateCommandQueue(context, device, 0, &err);
        CL_CHECK(err);
        std::ifstream in(kernelFile);
        if (!in) {
            fprintf(stderr, "cannot read %s\n", kernelFile.c_str());
            exit(1);
        }
        std::stringstream ss;
        ss << "#define REAL float\n#define STATE_COUNT " << gGpu.states << "\n"
           << "#define KW_GLOBAL_KERNEL __kernel\n#define KW_GLOBAL_VAR __global\n#define KW_RESTRICT restrict\n"
           << "#define KW_LOCAL_ID_0 get_local_id(0)\n#define KW_GROUP_ID_0 get_group_id(0)\n"
           << "#define KW_LOCAL_SIZE_0 get_local_size(0)\n#define KW_DEVICE_FUNC\n#define FW_OPENCL\n"
           << "#define KW_LOCAL_FENCE barrier(CLK_LOCAL_MEM_FENCE)\n"
           << in.rdbuf();
        const std::string source = ss.str();
        const char* src = source.c_str();
        cl_program program = clCreateProgramWithSource(context, 1, &src, NULL, &err);
        CL_CHECK(err);
        if (clBuildProgram(program, 1, &device, "-cl-fast-relaxed-math", NULL, NULL) != CL_SUCCESS) {
            char log[16384];
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, sizeof(log), log, NULL);
            fprintf(stderr, "build log:\n%s\n", log);
            exit(1);
        }
        kernel = clCreateKernel(program, "kernelContractPhase", &err);
        CL_CHECK(err);
        fused = clCreateKernel(program, "kernelContractFused", &err);
        CL_CHECK(err);
    }

    cl_mem buffer(size_t bytes, const void* host = NULL) {
        cl_int err;
        cl_mem m = clCreateBuffer(context, CL_MEM_READ_WRITE | (host ? CL_MEM_COPY_HOST_PTR : 0),
                                  std::max(bytes, (size_t) 16), (void*) host, &err);
        CL_CHECK(err);
        return m;
    }
};

// a phased list of steps, as kernelContractPhase records
struct Plan {
    std::vector<int> records;    // 16 ints per step
    std::vector<int> phaseStart; // phase p: steps [phaseStart[p], phaseStart[p + 1])
    int compositeSlots = 0;
};

struct Problem {
    const Tree& t;
    int P, C;
    size_t partialsSize() const { return (size_t) C * P * gGpu.states; }
    int partialsOffset(int buffer) const { return (int) ((buffer - t.n) * partialsSize()); }
    int matrixOffset(int index) const { return index * C * gGpu.states * gGpu.states; }
    int compositeOffset(int slot) const {
        return (int) ((size_t) slot * C * P * gGpu.states * gGpu.states);
    }
    int scaleOffset(int index) const { return index * P; }
};

void encodeInput(const Problem& pr, const beagle::contraction::Input& in, int* r) {
    const bool tip = in.buffer < pr.t.n;
    r[0] = tip ? in.buffer * pr.P : pr.partialsOffset(in.buffer);
    r[1] = tip ? 1 : 0;
    const bool identity = in.edge.kind == beagle::contraction::EDGE_IDENTITY;
    const bool composite = in.edge.kind == beagle::contraction::EDGE_COMPOSITE;
    r[2] = identity ? 0 : composite ? pr.compositeOffset(in.edge.index) : pr.matrixOffset(in.edge.index);
    r[3] = identity ? 2 : composite ? 1 : 0;
}

void encodeStep(const Problem& pr, const beagle::contraction::Step& st, std::vector<int>& records) {
    int r[16] = {0};
    r[0] = st.kind;
    r[1] = st.kind == beagle::contraction::STEP_COMPRESS ? pr.compositeOffset(st.dest) :
                                                           pr.partialsOffset(st.dest);
    r[2] = st.scaleMode;
    r[3] = st.scaleMode != beagle::contraction::SCALE_NONE ? pr.scaleOffset(st.scaleIndex) : 0;
    encodeInput(pr, st.child[0], r + 4);
    encodeInput(pr, st.child[1], r + 8);
    if (st.kind == beagle::contraction::STEP_COMPRESS) {
        const bool composite = st.top.kind == beagle::contraction::EDGE_COMPOSITE;
        r[12] = composite ? pr.compositeOffset(st.top.index) : pr.matrixOffset(st.top.index);
        r[13] = composite ? 1 : 0;
    }
    records.insert(records.end(), r, r + 16);
}

Plan planFromSchedule(const Problem& pr, const beagle::contraction::Schedule& s) {
    Plan plan;
    for (const auto& st : s.steps)
        encodeStep(pr, st, plan.records);
    plan.phaseStart = s.phaseStart;
    plan.compositeSlots = s.compositeSlots;
    return plan;
}

// the operations as given, one phase each
Plan planPerOp(const Problem& pr, const std::vector<int>& ops, int count) {
    Plan plan;
    plan.phaseStart.push_back(0);
    for (int u = 0; u < count; u++) {
        const int* op = &ops[u * BEAGLE_OP_COUNT];
        beagle::contraction::Step st;
        st.kind = beagle::contraction::STEP_NODE;
        st.op = u;
        st.dest = op[0];
        st.scaleMode = op[1] >= 0 ? beagle::contraction::SCALE_WRITE : beagle::contraction::SCALE_NONE;
        st.scaleIndex = op[1];
        st.child[0] = {op[3], {beagle::contraction::EDGE_MATRIX, op[4]}};
        st.child[1] = {op[5], {beagle::contraction::EDGE_MATRIX, op[6]}};
        st.top = {beagle::contraction::EDGE_MATRIX, -1};
        encodeStep(pr, st, plan.records);
        plan.phaseStart.push_back(u + 1);
    }
    return plan;
}

// double-precision partials (every internal node, scaled per node) and log likelihood
struct Reference {
    std::vector<std::vector<double> > partials; // [internal node][C][P][S]
    double logL = 0;
};

Reference reference(const Problem& pr, const Model& m, const std::vector<std::vector<int> >& tips,
                    const std::vector<int>& order) {
    const Tree& t = pr.t;
    Reference ref;
    ref.partials.assign(t.n - 1, std::vector<double>(pr.partialsSize()));
    std::vector<double> logScale(pr.P, 0.0), p;
    std::vector<std::vector<double> > mats(2 * t.n - 1);
    for (int v = 0; v < 2 * t.n - 1; v++)
        if (v != t.root)
            m.matrices(t.length[v], mats[v]); // [c][i][j]
    for (int v : order) {
        std::vector<double>& out = ref.partials[v - t.n];
        for (int k = 0; k < pr.P; k++) {
            double max = 0;
            for (int c = 0; c < pr.C; c++) {
                for (int i = 0; i < gGpu.states; i++) {
                    double prod = 1;
                    for (int child : {t.left[v], t.right[v]}) {
                        const double* M = &mats[child][(size_t) c * gGpu.states * gGpu.states + i * gGpu.states];
                        double sum = 0;
                        if (child < t.n) {
                            const int s = tips[child][k];
                            sum = s < gGpu.states ? M[s] : 1.0;
                        } else {
                            const double* L =
                                &ref.partials[child - t.n][((size_t) c * pr.P + k) * gGpu.states];
                            for (int j = 0; j < gGpu.states; j++)
                                sum += M[j] * L[j];
                        }
                        prod *= sum;
                    }
                    out[((size_t) c * pr.P + k) * gGpu.states + i] = prod;
                    max = std::max(max, prod);
                }
            }
            for (int c = 0; c < pr.C; c++)
                for (int i = 0; i < gGpu.states; i++)
                    out[((size_t) c * pr.P + k) * gGpu.states + i] /= max;
            logScale[k] += log(max);
        }
    }
    const std::vector<double>& root = ref.partials[t.root - t.n];
    for (int k = 0; k < pr.P; k++) {
        double site = 0;
        for (int c = 0; c < pr.C; c++)
            for (int i = 0; i < gGpu.states; i++)
                site += m.weights[c] * m.freqs[i] *
                        root[((size_t) c * pr.P + k) * gGpu.states + i];
        ref.logL += log(site) + logScale[k];
    }
    return ref;
}

struct Device {
    Gpu& gpu;
    cl_mem partials, states, matrices, composites, scale, records;
    size_t compositeBytes = 0, recordBytes = 0;
};

double run(Device& d, const Problem& pr, const Plan& plan, int reps) {
    const size_t needComposites = std::max((size_t) 1, (size_t) plan.compositeSlots) * pr.C * pr.P *
                                  gGpu.states * gGpu.states * sizeof(float);
    if (needComposites > d.compositeBytes) {
        if (d.compositeBytes)
            clReleaseMemObject(d.composites);
        d.composites = d.gpu.buffer(needComposites);
        d.compositeBytes = needComposites;
    }
    const size_t needRecords = plan.records.size() * sizeof(int);
    if (needRecords > d.recordBytes) {
        if (d.recordBytes)
            clReleaseMemObject(d.records);
        d.records = d.gpu.buffer(needRecords);
        d.recordBytes = needRecords;
    }
    CL_CHECK(clEnqueueWriteBuffer(d.gpu.queue, d.records, CL_TRUE, 0, needRecords, plan.records.data(), 0, NULL,
                                  NULL));
    cl_kernel k = d.gpu.kernel;
    CL_CHECK(clSetKernelArg(k, 0, sizeof(cl_mem), &d.partials));
    CL_CHECK(clSetKernelArg(k, 1, sizeof(cl_mem), &d.states));
    CL_CHECK(clSetKernelArg(k, 2, sizeof(cl_mem), &d.matrices));
    CL_CHECK(clSetKernelArg(k, 3, sizeof(cl_mem), &d.composites));
    CL_CHECK(clSetKernelArg(k, 4, sizeof(cl_mem), &d.scale));
    CL_CHECK(clSetKernelArg(k, 5, sizeof(cl_mem), &d.records));
    CL_CHECK(clSetKernelArg(k, 8, sizeof(int), &pr.P));
    CL_CHECK(clSetKernelArg(k, 9, sizeof(int), &pr.C));
    double best = 1e300;
    for (int rep = 0; rep <= reps; rep++) { // the first call warms up
        const auto start = std::chrono::steady_clock::now();
        for (size_t p = 0; p + 1 < plan.phaseStart.size(); p++) {
            const int first = plan.phaseStart[p];
            const int count = plan.phaseStart[p + 1] - first;
            CL_CHECK(clSetKernelArg(k, 6, sizeof(int), &first));
            CL_CHECK(clSetKernelArg(k, 7, sizeof(int), &count));
            const size_t local = 64;
            const size_t global = ((size_t) count * pr.P + local - 1) / local * local;
            CL_CHECK(clEnqueueNDRangeKernel(d.gpu.queue, k, 1, NULL, &global, &local, 0, NULL, NULL));
        }
        CL_CHECK(clFinish(d.gpu.queue));
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        if (rep > 0)
            best = std::min(best, us);
    }
    return best;
}

// the whole plan in one launch of kernelContractFused (groups of patternsPerGroup patterns walk the phases)
double runFused(Device& d, const Problem& pr, const Plan& plan, int reps, int patternsPerGroup) {
    run(d, pr, plan, 0);   // sizes the composite and record buffers and uploads the records
    const int phaseCount = (int) plan.phaseStart.size() - 1;
    cl_mem phases = d.gpu.buffer(plan.phaseStart.size() * sizeof(int), plan.phaseStart.data());
    cl_kernel k = d.gpu.fused;
    CL_CHECK(clSetKernelArg(k, 0, sizeof(cl_mem), &d.partials));
    CL_CHECK(clSetKernelArg(k, 1, sizeof(cl_mem), &d.states));
    CL_CHECK(clSetKernelArg(k, 2, sizeof(cl_mem), &d.matrices));
    CL_CHECK(clSetKernelArg(k, 3, sizeof(cl_mem), &d.composites));
    CL_CHECK(clSetKernelArg(k, 4, sizeof(cl_mem), &d.scale));
    CL_CHECK(clSetKernelArg(k, 5, sizeof(cl_mem), &d.records));
    CL_CHECK(clSetKernelArg(k, 6, sizeof(cl_mem), &phases));
    CL_CHECK(clSetKernelArg(k, 7, sizeof(int), &phaseCount));
    CL_CHECK(clSetKernelArg(k, 8, sizeof(int), &pr.P));
    CL_CHECK(clSetKernelArg(k, 9, sizeof(int), &pr.C));
    CL_CHECK(clSetKernelArg(k, 10, sizeof(int), &patternsPerGroup));
    const int groupSize = gGpu.groupSize;
    CL_CHECK(clSetKernelArg(k, 11, sizeof(int), &groupSize));
    const size_t local = groupSize;
    const size_t global = (size_t) ((pr.P + patternsPerGroup - 1) / patternsPerGroup) * local;
    double best = 1e300;
    for (int rep = 0; rep <= reps; rep++) {
        const auto start = std::chrono::steady_clock::now();
        CL_CHECK(clEnqueueNDRangeKernel(d.gpu.queue, k, 1, NULL, &global, &local, 0, NULL, NULL));
        CL_CHECK(clFinish(d.gpu.queue));
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        if (rep > 0)
            best = std::min(best, us);
    }
    clReleaseMemObject(phases);
    return best;
}

// root log likelihood and the largest normalized-partials difference against the reference
void verify(Device& d, const Problem& pr, const Model& m, const Reference& ref, const std::vector<int>& nodes,
            double& logL, double& worst) {
    const Tree& t = pr.t;
    std::vector<float> all((size_t) (t.n - 1) * pr.partialsSize()), scale((size_t) (t.n - 1) * pr.P);
    CL_CHECK(clEnqueueReadBuffer(d.gpu.queue, d.partials, CL_TRUE, 0, all.size() * sizeof(float), all.data(), 0,
                                 NULL, NULL));
    CL_CHECK(clEnqueueReadBuffer(d.gpu.queue, d.scale, CL_TRUE, 0, scale.size() * sizeof(float), scale.data(), 0,
                                 NULL, NULL));
    worst = 0;
    for (int v : nodes) {
        const float* g = &all[(size_t) (v - t.n) * pr.partialsSize()];
        const std::vector<double>& r = ref.partials[v - t.n];
        for (int k = 0; k < pr.P; k++) {
            double mg = 0;
            for (int c = 0; c < pr.C; c++)
                for (int i = 0; i < gGpu.states; i++)
                    mg = std::max(mg, (double) g[((size_t) c * pr.P + k) * gGpu.states + i]);
            for (int c = 0; c < pr.C; c++)
                for (int i = 0; i < gGpu.states; i++) {
                    const size_t x = ((size_t) c * pr.P + k) * gGpu.states + i;
                    worst = std::max(worst, std::fabs(g[x] / mg - r[x])); // reference is normalized per pattern
                }
        }
    }
    logL = 0;
    const float* root = &all[(size_t) (t.root - t.n) * pr.partialsSize()];
    for (int k = 0; k < pr.P; k++) {
        double site = 0;
        for (int c = 0; c < pr.C; c++)
            for (int i = 0; i < gGpu.states; i++)
                site += m.weights[c] * m.freqs[i] *
                        root[((size_t) c * pr.P + k) * gGpu.states + i];
        double logScale = 0;
        for (int v = t.n; v < 2 * t.n - 1; v++)
            logScale += log((double) scale[(size_t) (v - t.n) * pr.P + k]);
        logL += log(site) + logScale;
    }
}

int gFailures = 0;

void runTree(Gpu& gpu, const std::string& shape, int n, int P) {
    const int C = gGpu.categories;
    Tree t = makeTree(shape, n, gGpu.bias);
    Model m(gGpu.states, C);
    Problem pr{t, P, C};
    std::vector<std::vector<int> > tips(n, std::vector<int>(P));
    for (auto& tip : tips)
        for (int& s : tip)
            s = uniform() < 0.02 ? gGpu.states : uniformInt(gGpu.states);

    std::vector<int> all;
    t.postOrder(t.root, all);
    int deepest = 0, depth = -1;
    for (int v = 0; v < n; v++) {
        const int dd = (int) pathToRoot(t, v).size();
        if (dd > depth) {
            depth = dd;
            deepest = v;
        }
    }
    const double depthLogRatio = depth / std::log2((double) std::max(n, 2));
    const std::vector<int> path = pathToRoot(t, deepest);
    const Reference ref = reference(pr, m, tips, all);

    // device data
    std::vector<int> states((size_t) n * P);
    for (int v = 0; v < n; v++)
        std::copy(tips[v].begin(), tips[v].end(), states.begin() + (size_t) v * P);
    std::vector<float> mats((size_t) (2 * n - 1) * C * gGpu.states * gGpu.states, 0.0f);
    std::vector<double> p;
    for (int v = 0; v < 2 * n - 1; v++) {
        if (v == t.root)
            continue;
        m.matrices(t.length[v], p); // [c][i][j]
        for (int c = 0; c < C; c++)
            for (int i = 0; i < gGpu.states; i++)
                for (int j = 0; j < gGpu.states; j++)
                    mats[(size_t) v * C * gGpu.states * gGpu.states + c * gGpu.states * gGpu.states +
                         j * gGpu.states + i] =
                        (float) p[(size_t) c * gGpu.states * gGpu.states + i * gGpu.states + j];
    }
    Device d{gpu};
    d.partials = gpu.buffer((size_t) (n - 1) * pr.partialsSize() * sizeof(float));
    d.states = gpu.buffer(states.size() * sizeof(int), states.data());
    d.matrices = gpu.buffer(mats.size() * sizeof(float), mats.data());
    d.scale = gpu.buffer((size_t) (n - 1) * P * sizeof(float));

    for (int which = 0; which < 2; which++) {
        const std::vector<int>& nodes = which == 0 ? all : path;
        const std::vector<int> ops = operationsFor(t, nodes, 1);
        const int count = (int) nodes.size();
        beagle::contraction::Schedule levels, contract;
        beagle::contraction::buildSchedule(ops.data(), count, BEAGLE_OP_COUNT, 0, levels, gGpu.expand,
                                           gGpu.partial);
        // The level schedule's phase count is the depth of this update's dirty-operation forest.
        const double effectiveDepthLogRatio =
            levels.phaseCount() / std::log2((double) std::max(count, 2));
        beagle::contraction::buildSchedule(ops.data(), count, BEAGLE_OP_COUNT, gGpu.minChain, contract, gGpu.expand,
                                           gGpu.partial, gGpu.minDepthLogRatio,
                                           gGpu.maxCompressionsPerPhaseSaved);
        const int phaseSavings = levels.phaseCount() - contract.phaseCount();
        const double compressionsPerPhaseSaved = phaseSavings > 0 ?
            contract.compressCount / (double) phaseSavings : 0.0;
        std::vector<char> removed(count, 0);
        for (int u : contract.removed)
            removed[u] = 1;
        std::vector<int> contractNodes;
        for (int u = 0; u < count; u++)
            if (gGpu.expand || !removed[u])
                contractNodes.push_back(nodes[u]);
        const Plan plans[3] = {planPerOp(pr, ops, count), planFromSchedule(pr, levels),
                               planFromSchedule(pr, contract)};
        printf("%-9s \t %6d %6d %8.2f %8.2f   %-4s %6d \t|", shape.c_str(), n, P, depthLogRatio,
               effectiveDepthLogRatio, which == 0 ? "full" : "path", count);
        double times[5];
        bool ok = true;
        for (int x = 0; x < 5; x++) {
            // the path recomputes its nodes from clean siblings that the full traversal left: rerunning it is idempotent
            times[x] = x < 3 ? run(d, pr, plans[x], gGpu.reps) : runFused(d, pr, plans[x - 2], gGpu.reps, gGpu.patternsPerGroup);
            double logL, worst;
            const std::vector<int>& checkedNodes = x == 2 || x == 4 ? contractNodes : nodes;
            verify(d, pr, m, ref, checkedNodes, logL, worst);
            const bool good = std::fabs(logL - ref.logL) <= 2e-5 * std::fabs(ref.logL) + 1e-2 && worst < 1e-3;
            if (!good) {
                printf(" [FAIL %s: logL %.6f vs %.6f, partials %.2e]",
                       x == 0 ? "per-op" : x == 1 ? "levels" : x == 2 ? "contract" : x == 3 ? "levels-fused" : "contract-fused",
                       logL, ref.logL, worst);
                gFailures++;
            }
            ok = ok && good;
        }
        char compressionRatio[24];
        if (phaseSavings > 0)
            snprintf(compressionRatio, sizeof(compressionRatio), "%.1f", compressionsPerPhaseSaved);
        else
            snprintf(compressionRatio, sizeof(compressionRatio), "n/a");
        printf(" %7zu %9.1f | %6zu %9.1f | %6zu %6d %6d %8s %9.1f | %9.1f %9.1f | %6.2fx %6.2fx %6.2fx %s\n",
               plans[0].phaseStart.size() - 1, times[0], plans[1].phaseStart.size() - 1, times[1],
               plans[2].phaseStart.size() - 1, contract.compressCount, phaseSavings,
               compressionRatio, times[2], times[3], times[4],
               times[0] / times[2], times[1] / times[2], std::min(times[1], times[2]) / std::min(times[3], times[4]),
               ok ? "ok" : "FAIL");
        fflush(stdout);
    }
    clReleaseMemObject(d.partials);
    clReleaseMemObject(d.states);
    clReleaseMemObject(d.matrices);
    clReleaseMemObject(d.scale);
    if (d.compositeBytes)
        clReleaseMemObject(d.composites);
    if (d.recordBytes)
        clReleaseMemObject(d.records);
}

} // namespace

int main(int argc, char** argv) {
    // auto shapes = {"balanced", "random", "serial", "pectinate"};
    std::vector<const char*> shapes = {"balanced", "biased-random", "pectinate"};
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() { return i + 1 < argc ? argv[++i] : (char*) "0"; };
        if (a == "--n")
            gGpu.n.push_back(atoi(next()));
        else if (a == "--patterns")
            gGpu.patterns.push_back(atoi(next()));
        else if (a == "--states")
            gGpu.states = atoi(next());
        else if (a == "--categories")
            gGpu.categories = atoi(next());
        else if (a == "--reps")
            gGpu.reps = atoi(next());
        else if (a == "--min-chain")
            gGpu.minChain = atoi(next());
        else if (a == "--min-depth-log-ratio")
            gGpu.minDepthLogRatio = atof(next());
        else if (a == "--max-compressions-per-phase-saved")
            gGpu.maxCompressionsPerPhaseSaved = atof(next());
        else if (a == "--bias")
            gGpu.bias = atof(next());
        else if (a == "--expand")
            gGpu.expand = atoi(next()) != 0;
        else if (a == "--partial")
            gGpu.partial = atoi(next()) != 0;
        else if (a == "--patterns-per-group")
            gGpu.patternsPerGroup = atoi(next());
        else if (a == "--group-size")
            gGpu.groupSize = atoi(next());
        else if (a == "--seed")
            gGpu.seed = (unsigned) atoi(next());
        else if (a == "--kernels")
            gGpu.kernels = next();
        else if (a == "--balanced")
            shapes = {"balanced"};
        else if (a == "--random")
            shapes = {"random"};
        else if (a == "--biased-random")
            shapes = {"biased-random"};
        else if (a == "--serial")
            shapes = {"serial"};
        else if (a == "--pectinate")
            shapes = {"pectinate"};
        else {
            fprintf(stderr, "unknown option %s\n", a.c_str());
            return 2;
        }
    }
    if (gGpu.states <= 0) {
        fprintf(stderr, "--states must be positive\n");
        return 2;
    }
    if (!std::isfinite(gGpu.minDepthLogRatio) || gGpu.minDepthLogRatio < 0) {
        fprintf(stderr, "--min-depth-log-ratio must be finite and nonnegative\n");
        return 2;
    }
    if (!std::isfinite(gGpu.maxCompressionsPerPhaseSaved) || gGpu.maxCompressionsPerPhaseSaved < 0) {
        fprintf(stderr, "--max-compressions-per-phase-saved must be finite and nonnegative\n");
        return 2;
    }
    if (!std::isfinite(gGpu.bias) || gGpu.bias < 0) {
        fprintf(stderr, "--bias must be finite and nonnegative\n");
        return 2;
    }
    if (gGpu.n.empty())
        gGpu.n = {1000, 10000};
    if (gGpu.patterns.empty())
        gGpu.patterns = {10, 100, 1000};
    gRng.seed(gGpu.seed);
    Gpu gpu;
    gpu.init(gGpu.kernels);
    printf("%s, OpenCL single precision, S %d, C %d, scale writes at every node; minimum wall time (us) per "
           "updatePartials over %d calls; contraction with minimum chain %d, per-phase depth/log2(node count) "
           "threshold %.2f, max compressions/active-depth saved %.1f (0 disables), "
           "expand %d, partial %d, biased-random bias %.2f. "
           "speedup = per-op / contract and "
           "levels / contract.\n\n", gpu.name.c_str(), gGpu.states, gGpu.categories, gGpu.reps, gGpu.minChain,
           gGpu.minDepthLogRatio, gGpu.maxCompressionsPerPhaseSaved, gGpu.expand, gGpu.partial, gGpu.bias);
    printf("%-9s \t %6s %6s %8s %8s %-4s %6s | %7s %9s | %6s %9s | %6s %6s %6s %8s %9s | %9s %9s | %7s %7s %7s\n",
           "shape", "n", "P", "start-ratio", "eff-start", "what", "ops", "per-op", "time", "levels", "time",
           "phases", "compr", "dPhase", "comp/dPhase", "time", "lvl-F", "contr-F", "vs op", "vs lvl", "F gain");
    for (int P : gGpu.patterns)
        for (int n : gGpu.n)
            for (const char* shape : shapes)
                runTree(gpu, shape, n, P);
    printf("%s (%d failures)\n", gFailures ? "FAILED" : "PASSED", gFailures);
    return gFailures ? 1 : 0;
}
