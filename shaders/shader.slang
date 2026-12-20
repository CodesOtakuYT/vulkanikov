struct Params
{
    uint *in;
    uint *out;
    uint width;
    uint height;
    int axis;
};

[[vk::push_constant]]
Params params;

const static float3 REC709_LUMA = float3(0.2126, 0.7152, 0.0722);

[shader("compute")]
[numthreads(16, 16, 1)]
func main_add(uint3 tid: SV_DispatchThreadID) -> void
{
    let x = tid.x;
    let y = tid.y;

    if(x >= params.width || y >= params.height)
        return;

    uint4 c = uint4(0);

    let k = 64;
    let kernelSize = k * 2 + 1;

    for(int i = -k; i <= k; i++) {
        let rgba = unpackUint4x8ToUint32(params.in[f(x, y, params.axis, i)]);
        c += rgba;
    }

    c /= kernelSize;

    params.out[f(x, y, 0, 0)] = packUint4x8(c);
}

func f(int x, int y, int axis, int offset) -> uint {
    let sx = clamp(x + select(axis == -1, offset, 0), 0, int(params.width) - 1);
    let sy = clamp(y + select(axis == 1, offset, 0), 0, int(params.height) - 1);
    return sy * params.width + sx;
}

func gray(float3 color) -> float {
    return dot(color, REC709_LUMA);
}