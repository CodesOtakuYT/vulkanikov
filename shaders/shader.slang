struct Params
{
    uint *lhs;
    uint *rhs;
    uint *out;
    uint count;
};

[[vk_push_constant]]
Params params;

[shader("compute")]
[numthreads(128, 1, 1)]
void main_add(uint3 tid: SV_DispatchThreadID)
{
    let i = tid.x;
    if (i >= params.count)
        return;
    params.out[i] = params.lhs[i] + params.rhs[i];
}
