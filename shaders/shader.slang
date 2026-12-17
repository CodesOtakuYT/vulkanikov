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

    let pixel = params.in[i];

    let rgba = uint4(
        (pixel >> 0) & 255,
        (pixel >> 8) & 255,
        (pixel >> 16) & 255,
        (pixel >> 24) & 255,
    );

    let coefficients = float3(0.2126, 0.7152, 0.0722);
    let gray = dot(rgba.rgb, coefficients);
    let gray8 = uint(gray);

    params.out[i] = 
        (rgba.a << 24) |
        (gray8 << 16) |
        (gray8 << 8) |
        gray8;
}
