struct Params
{
    uint *in;
    uint *out;
    uint width;
    uint height;
};

[[vk_push_constant]]
Params params;

[shader("compute")]
[numthreads(16, 16, 1)]
void main_add(uint3 tid: SV_DispatchThreadID)
{
    let x = tid.x;
    let y = tid.y;

    if(x >= params.width || y >= params.height)
        return;

    let i = y * params.width + x;

    let rgba = unpackUint4x8ToUint32(params.in[i]);
    let coefficients = float3(0.2126, 0.7152, 0.0722);
    let gray = uint(dot(rgba.rgb, coefficients));
    params.out[i] = packUint4x8(uint4(uint3(gray), rgba.a));
}
