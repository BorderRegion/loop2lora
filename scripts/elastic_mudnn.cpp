#include <cstdint>
#include <initializer_list>
#include <memory>
#include <mudnncxx/mudnn.h>

namespace dnn = musa::dnn;

namespace {
struct BroadcastPlan {
    dnn::Handle handle{0};
    dnn::BatchMatMul op;
    dnn::Tensor vectors, weight, output;
    bool column;
};

void check(dnn::Status status) {
    if (status != dnn::Status::SUCCESS) throw status;
}

void tensor(dnn::Tensor& t, void* ptr, std::initializer_list<int64_t> shape) {
    check(t.SetType(dnn::Tensor::Type::BFLOAT16));
    check(t.SetNdInfo(shape));
    check(t.SetAddr(ptr));
}
}

extern "C" int elastic_broadcast_create(
    void** result, void* vectors, void* weight, void* output, int batch,
    int n, int k, int column, int scalar) {
    if (!result || !vectors || !weight || !output || batch < 1 || n < 1 || k < 1) return -1;
    try {
        auto plan = std::make_unique<BroadcastPlan>();
        plan->column = column;
        tensor(plan->weight, weight, {1,n,k});
        if (column) {
            tensor(plan->vectors, vectors, {batch,k,1});
            tensor(plan->output, output, {batch,n,1});
        } else {
            tensor(plan->vectors, vectors, {batch,1,k});
            tensor(plan->output, output, {batch,1,n});
        }
        check(plan->op.SetTranspose(false, !column));
        using Mode = dnn::BatchMatMul::ComputeMode;
        check(plan->op.SetComputeMode(scalar ? Mode::SCALAR : Mode::TENSOR));
        check(plan->op.SetAlpha(1));
        check(plan->op.SetBeta(0));
        *result = plan.release();
        return 0;
    } catch (dnn::Status status) {
        return static_cast<int>(status);
    } catch (...) {
        return -2;
    }
}

extern "C" int elastic_broadcast_run(void* opaque, void* stream) {
    if (!opaque) return -1;
    try {
        auto& p = *static_cast<BroadcastPlan*>(opaque);
        check(p.handle.SetStream(static_cast<musaStream_t>(stream)));
        const auto& a = p.column ? p.weight : p.vectors;
        const auto& b = p.column ? p.vectors : p.weight;
        return static_cast<int>(p.op.Run(p.handle,p.output,a,b));
    } catch (dnn::Status status) {
        return static_cast<int>(status);
    } catch (...) {
        return -2;
    }
}

extern "C" void elastic_broadcast_destroy(void* opaque) {
    delete static_cast<BroadcastPlan*>(opaque);
}
