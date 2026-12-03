import Foundation
import Metal
import PVSlangRuntime
import Testing

@Suite("Nearest picture interpolation")
struct PictureInterpolationTests {
    // The original iCube quad, with explicit positions and UVs like its vertex buffer.
    // Derive the expected readback on the same GPU, since interpolation precision varies.
    private let referenceShader = """
    #include <metal_stdlib>
    using namespace metal;
    struct V { float4 position [[position]]; float2 uv; };
    vertex V referenceVertex(uint index [[vertex_id]], constant uint &flip [[buffer(0)]]) {
        constexpr float2 corners[] = {{0,1}, {1,1}, {0,0}, {1,0}};
        constexpr uint flippedIndices[] = {0, 2, 1, 3};
        float2 p = corners[flip ? flippedIndices[index] : index];
        return {float4(2*p.x-1, 1-2*p.y, 0, 1), float2(p.x, flip ? 1-p.y : p.y)};
    }
    fragment float4 referencePixel(V v [[stage_in]], texture2d<half, access::read> source [[texture(0)]]) {
        uint2 size(source.get_width(), source.get_height());
        return float4(source.read(min(uint2(saturate(v.uv) * float2(size)), size - 1)));
    }
    """

    @Test(arguments: [false, true]) func fractionalScaleUsesOriginalStrip(flip: Bool) throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        func texture(width: Int, height: Int) throws -> MTLTexture {
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: width,
                                                                       height: height, mipmapped: false)
            descriptor.storageMode = .shared
            descriptor.usage = [.shaderRead, .renderTarget]
            return try #require(device.makeTexture(descriptor: descriptor))
        }

        let source = try texture(width: 32, height: 24)
        let colors = (0..<768).map { UInt32(0xff000000) | UInt32($0) }
        colors.withUnsafeBytes {
            source.replace(region: MTLRegionMake2D(0, 0, 32, 24), mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: 128)
        }
        let library = try device.makeLibrary(source: referenceShader, options: nil)
        let pipeline = MTLRenderPipelineDescriptor()
        pipeline.colorAttachments[0].pixelFormat = .bgra8Unorm
        pipeline.vertexFunction = library.makeFunction(name: "referenceVertex")
        pipeline.fragmentFunction = library.makeFunction(name: "referencePixel")
        let reference = try device.makeRenderPipelineState(descriptor: pipeline)
        let compositor = try MetalPictureCompositor(device: device, pixelFormat: .bgra8Unorm)

        func frame(referenceQuad: Bool) throws -> Data {
            // A 5.5x scale places pixel centers on source texel boundaries.
            let target = try texture(width: 176, height: 132)
            let pass = MTLRenderPassDescriptor()
            pass.colorAttachments[0].texture = target
            pass.colorAttachments[0].loadAction = .clear
            pass.colorAttachments[0].storeAction = .store
            let command = try #require(queue.makeCommandBuffer())
            if referenceQuad {
                var flipped: UInt32 = flip ? 1 : 0
                let encoder = try #require(command.makeRenderCommandEncoder(descriptor: pass))
                encoder.setRenderPipelineState(reference)
                encoder.setVertexBytes(&flipped, length: MemoryLayout<UInt32>.size, index: 0)
                encoder.setFragmentTexture(source, index: 0)
                encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
                encoder.endEncoding()
            } else {
                let encoded = compositor.render(source, sourceRect: CGRect(x: 0, y: 0, width: 32, height: 24),
                                                destination: CGRect(x: 0, y: 0, width: 176, height: 132),
                                                flipVertically: flip, commandBuffer: command, renderPassDescriptor: pass)
                try #require(encoded)
            }
            command.commit()
            command.waitUntilCompleted()
            try #require(command.status == .completed)
            var pixels = Data(count: target.width * target.height * 4)
            pixels.withUnsafeMutableBytes {
                target.getBytes($0.baseAddress!, bytesPerRow: target.width * 4,
                                from: MTLRegionMake2D(0, 0, target.width, target.height), mipmapLevel: 0)
            }
            return pixels
        }
        let original = try frame(referenceQuad: true)
        let actual = try frame(referenceQuad: false)
        #expect(actual == original)
    }
}
