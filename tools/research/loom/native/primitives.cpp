// Tensor primitives for the JDK research adapter. The model graph and cache policy live in Java.
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <c10/core/InferenceMode.h>
#include <jni.h>
#include <algorithm>
#include <stdexcept>
#include <vector>
#include <unordered_map>

using at::Tensor;
static Tensor& tensor(jlong h) {
    if (!h) throw std::invalid_argument("Missing tensor");
    return *reinterpret_cast<Tensor*>(h);
}
// Optional instrumentation of Java-owned tensor handles. Internal library and driver scratch are separate.
struct LiveStorage { size_t bytes=0; size_t aliases=0; size_t cacheAliases=0; bool weight=false; };
struct Owner { const void* storage; bool cache; };
static bool track=false;
static std::unordered_map<const void*,LiveStorage> live;
static std::unordered_map<jlong,Owner> owners;
static size_t bytes=0, cacheBytes=0, peakBytes=0, peakWorkspace=0, peakCache=0;
static void recordPeaks() {
    peakBytes=std::max(peakBytes,bytes);peakCache=std::max(peakCache,cacheBytes);
    peakWorkspace=std::max(peakWorkspace,bytes-cacheBytes);
}
static jlong handle(Tensor value, bool checkpoint=false) {
    auto address=reinterpret_cast<jlong>(new Tensor(std::move(value)));
    if(track) {
        auto& st=tensor(address).storage();auto* id=st.unsafeGetStorageImpl();
        auto& entry=live[id];
        if(entry.aliases++==0) {
            entry.bytes=st.nbytes();entry.weight=checkpoint;
            if(!checkpoint)bytes+=entry.bytes;
        }
        owners.emplace(address,Owner{id,false});recordPeaks();
    }
    return address;
}
static void error(JNIEnv* env, const std::exception& e) { env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), e.what()); }
#define NAME(f) Java_org_dynamisengine_nn_research_loom_Ops_##f
#define START try { c10::InferenceMode guard;
#define FINISH } catch (const std::exception& e) { error(env,e); return 0; }
#define OP(f,...) extern "C" JNIEXPORT jlong JNICALL NAME(f)(JNIEnv* env, jclass, __VA_ARGS__)
static std::vector<int64_t> dims(JNIEnv* env, jlongArray a) {
    std::vector<jlong> values(env->GetArrayLength(a));
    env->GetLongArrayRegion(a, 0, values.size(), values.data());
    return std::vector<int64_t>(values.begin(), values.end());
}
static at::Device device(jboolean mps) { return at::Device(mps ? at::kMPS : at::kCPU); }

OP(weight, jlong address, jlongArray shape, jboolean mps) {
    START
    auto t=at::from_blob(reinterpret_cast<void*>(address), dims(env,shape), at::TensorOptions().dtype(at::kBFloat16));
    return handle(t.to(device(mps)),true);
    FINISH
}
OP(tokens, jintArray ids, jboolean mps) {
    START
    std::vector<jint> v(env->GetArrayLength(ids));
    env->GetIntArrayRegion(ids, 0, v.size(), v.data());
    return handle(at::tensor(std::vector<int64_t>(v.begin(),v.end()),at::kLong).to(device(mps)));
    FINISH
}
OP(linear, jlong x, jlong w, jlong b) {
    START return handle(at::linear(tensor(x),tensor(w),b?std::optional<Tensor>(tensor(b)):std::nullopt)); FINISH
}
OP(layerNorm, jlong x, jlong w, jlong b, jdouble eps) {
    START auto &v=tensor(x); return handle(at::layer_norm(v.to(at::kFloat),{v.size(-1)},tensor(w).to(at::kFloat),tensor(b).to(at::kFloat),eps).to(v.scalar_type())); FINISH
}
OP(rms, jlong x, jdouble eps, jint axes) {
    START auto& v=tensor(x);auto f=v.to(at::kFloat);
    std::vector<int64_t> ds=axes==2?std::vector<int64_t>{-2,-1}:std::vector<int64_t>{-1};
    return handle((f*(f.square().mean(ds,true)+eps).rsqrt()).to(v.scalar_type())); FINISH
}
OP(gelu,jlong x,jboolean approximate) {
    START return handle(at::gelu(tensor(x), approximate?"tanh":"none")); FINISH
}
OP(view,jlong x,jlongArray shape) {
    START return handle(tensor(x).reshape(dims(env,shape))); FINISH
}
OP(sigmoid,jlong x) { START return handle(tensor(x).sigmoid()); FINISH }
OP(cast,jlong x,jboolean fp32) { START return handle(tensor(x).to(fp32?at::kFloat:at::kBFloat16)); FINISH }
OP(add,jlong a,jlong b) { START return handle(tensor(a)+tensor(b)); FINISH }
OP(multiply,jlong a,jlong b) { START return handle(tensor(a)*tensor(b)); FINISH }
OP(scale,jlong x,jdouble scalar) { START return handle(tensor(x)*scalar); FINISH }
OP(divide,jlong x,jdouble scalar) { START return handle(tensor(x)/scalar); FINISH }
OP(complement,jlong x) { START return handle(1.0-tensor(x)); FINISH }
OP(cat,jlong a,jlong b,jint axis) { START return handle(at::cat({tensor(a),tensor(b)},axis)); FINISH }
OP(selectRows,jlong x,jlong tokens) { START return handle(tensor(x).index_select(0,tensor(tokens))); FINISH }
OP(slice,jlong x,jint axis,jint start,jint end) { START return handle(tensor(x).slice(axis,start,end)); FINISH }
OP(own,jlong x,jboolean copy) { START return handle(copy?tensor(x).clone():tensor(x)); FINISH }
OP(contract,jlong a,jlong b,jint kind) {
    START
    const char* equation;
    switch(kind) {
        case 0: equation="tnk,tkd->tnd";break;
        case 1: equation="nk,tkd->tnd";break;
        case 2: equation="tnk,tnd->tkd";break;
        default:throw std::invalid_argument("Invalid contraction");
    }
    return handle(at::einsum(equation,{tensor(a),tensor(b)})); FINISH
}
OP(rope,jlong input,jint past,jint width,jdouble maxScale) {
    START
    auto& x=tensor(input);auto f=x.options().dtype(at::kFloat);
    auto freq=at::arange(width/2,f)*2.0/width;
    auto ts=at::pow(maxScale,freq);
    auto angle=at::arange(past,past+x.size(0),f).reshape({-1,1,1})/ts;
    auto c=angle.cos().to(x.scalar_type()),s=angle.sin().to(x.scalar_type());
    auto a=x.slice(-1,x.size(-1)-width,x.size(-1)-width/2);
    auto b=x.slice(-1,x.size(-1)-width/2);
    return handle(at::cat({x.slice(-1,0,x.size(-1)-width),a*c-b*s,b*c+a*s},-1)); FINISH
}
OP(attention,jlong qh,jlong kh,jlong vh,jint past) {
    START
    auto& q=tensor(qh);auto& k=tensor(kh);auto v=tensor(vh);int d=v.size(-1);
    auto seq=at::arange(k.size(0),q.options().dtype(at::kLong));
    auto allowed=seq.unsqueeze(0)<seq.slice(0,past).unsqueeze(1);
    auto empty=~allowed.any(-1);
    auto mask=(allowed|empty.unsqueeze(-1)).unsqueeze(0).unsqueeze(0);
    if(q.device().is_mps() && d!=q.size(-1)) v=at::constant_pad_nd(v,{0,q.size(-1)-d},0.0);
    auto out=at::scaled_dot_product_attention(q.transpose(0,1).unsqueeze(0),k.transpose(0,1).unsqueeze(0),
        v.transpose(0,1).unsqueeze(0),mask,0.0,false,1.0).squeeze(0).transpose(0,1).slice(-1,0,d);
    return handle(out.masked_fill(empty.view({-1,1,1}),0)); FINISH
}
extern "C" JNIEXPORT void JNICALL NAME(free)(JNIEnv*,jclass,jlong h) {
    if(track) {
        auto owner=owners.find(h);
        if(owner!=owners.end()) {
            auto it=live.find(owner->second.storage);auto& entry=it->second;
            if(owner->second.cache && --entry.cacheAliases==0 && !entry.weight)cacheBytes-=entry.bytes;
            if(--entry.aliases==0) { if(!entry.weight)bytes-=entry.bytes;live.erase(it); }
            owners.erase(owner);recordPeaks();
        }
    }
    delete reinterpret_cast<Tensor*>(h);
}
extern "C" JNIEXPORT void JNICALL NAME(trackStorage)(JNIEnv*,jclass) {track=true;}
extern "C" JNIEXPORT void JNICALL NAME(tagCache)(JNIEnv*,jclass,jlong h) {
    if(!track)return;
    auto& owner=owners.at(h);auto& entry=live.at(owner.storage);
    if(!owner.cache) {owner.cache=true;if(entry.cacheAliases++==0 && !entry.weight)cacheBytes+=entry.bytes;}
    recordPeaks();
}
extern "C" JNIEXPORT jlongArray JNICALL NAME(peaks)(JNIEnv* env,jclass) {
    jlong data[]={(jlong)bytes,(jlong)cacheBytes,(jlong)peakBytes,(jlong)peakCache,(jlong)peakWorkspace};
    auto a=env->NewLongArray(5);if(a)env->SetLongArrayRegion(a,0,5,data);return a;
}
extern "C" JNIEXPORT void JNICALL NAME(threads)(JNIEnv* env,jclass,jint threads) {
    try { at::set_num_threads(threads); } catch(const std::exception& e) { error(env,e); }
}
extern "C" JNIEXPORT jfloatArray JNICALL NAME(floats)(JNIEnv* env,jclass,jlong h) {
    try {
        auto f=tensor(h).to(at::kCPU,at::kFloat).contiguous();
        auto a=env->NewFloatArray(f.numel());
        if(a) env->SetFloatArrayRegion(a,0,f.numel(),f.data_ptr<float>());
        return a;
    } catch(const std::exception& e) { error(env,e);return nullptr; }
}
#include <ATen/detail/MPSHooksInterface.h>
extern "C" JNIEXPORT jlong JNICALL NAME(allocated)(JNIEnv* env,jclass,jboolean driver) {
    try {
        const auto& hooks=at::detail::getMPSHooks();
        return driver?hooks.getDriverAllocatedMemory():hooks.getCurrentAllocatedMemory();
    } catch(const std::exception& e) { error(env,e);return 0; }
}
extern "C" JNIEXPORT void JNICALL NAME(sync)(JNIEnv* env,jclass) {
    try {at::detail::getMPSHooks().deviceSynchronize();} catch(const std::exception& e) {error(env,e);}
}
