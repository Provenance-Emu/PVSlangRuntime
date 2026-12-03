// Copyright 2026 Provenance Emu. All rights reserved.
#include <metal_stdlib>
using namespace metal;

struct PictureVertex {
    float4 position [[position]];
    float2 uv;
};

vertex PictureVertex pv_picture_vertex(uint id [[vertex_id]], constant uint &flip [[buffer(0)]]) {
    float2 uv = float2(id & 1, id >> 1);
    return {float4(uv.x * 2 - 1, 1 - uv.y * 2, 0, 1), float2(uv.x, flip ? 1 - uv.y : uv.y)};
}

fragment float4 pv_picture_fragment(PictureVertex in [[stage_in]],
                                    texture2d<half, access::read> source [[texture(0)]],
                                    constant uint4 &region [[buffer(0)]]) {
    uint2 pixel = min(uint2(saturate(in.uv) * float2(region.zw)), region.zw - 1);
    return float4(source.read(region.xy + pixel));
}
