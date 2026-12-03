// Copyright 2026 Provenance Emu. All rights reserved.
import Foundation
import Metal

/// Encodes a nearest-neighbour crop into an existing render pass. A video thread owns the
/// compositor and may reuse it across output sizes. The caller submits the command buffer.
public final class MetalPictureCompositor {
    private let pipeline: MTLRenderPipelineState
    public let pixelFormat: MTLPixelFormat

    public init(device: MTLDevice, pixelFormat: MTLPixelFormat) throws {
        self.pixelFormat = pixelFormat
        let library = try RuntimeLibrary.library(for: device, source: .pictureComposite)
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.label = "Cropped picture"
        descriptor.vertexFunction = library.makeFunction(name: "pv_picture_vertex")
        descriptor.fragmentFunction = library.makeFunction(name: "pv_picture_fragment")
        descriptor.colorAttachments[0].pixelFormat = pixelFormat
        pipeline = try device.makeRenderPipelineState(descriptor: descriptor)
    }

    /// Source coordinates are integral texels. Destination coordinates are in drawable pixels.
    @discardableResult
    public func render(_ source: MTLTexture, sourceRect: CGRect, destination: CGRect,
                       flipVertically: Bool = false, commandBuffer: MTLCommandBuffer,
                       renderPassDescriptor descriptor: MTLRenderPassDescriptor) -> Bool {
        guard let attachment = descriptor.colorAttachments[0], let target = attachment.texture,
              target.pixelFormat == pixelFormat, target.sampleCount == 1,
              (0..<target.mipmapLevelCount).contains(attachment.level),
              target.usage.isEmpty || target.usage.contains(.renderTarget),
              source.textureType == .type2D, !source.isFramebufferOnly,
              source.usage.isEmpty || source.usage.contains(.shaderRead),
              source.device === pipeline.device, target.device === pipeline.device,
              commandBuffer.device === pipeline.device,
              !sourceRect.isEmpty, sourceRect == sourceRect.integral,
              CGRect(x: 0, y: 0, width: source.width, height: source.height).contains(sourceRect),
              !destination.isEmpty,
              CGRect(x: 0, y: 0, width: max(1, target.width >> attachment.level),
                     height: max(1, target.height >> attachment.level)).contains(destination),
              let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor)
        else { return false }
        var region = SIMD4(UInt32(sourceRect.minX), UInt32(sourceRect.minY),
                           UInt32(sourceRect.width), UInt32(sourceRect.height))
        var flip: UInt32 = flipVertically ? 1 : 0
        encoder.setRenderPipelineState(pipeline)
        encoder.setViewport(MTLViewport(originX: destination.minX, originY: destination.minY,
                                       width: destination.width, height: destination.height, znear: 0, zfar: 1))
        encoder.setVertexBytes(&flip, length: MemoryLayout.size(ofValue: flip), index: 0)
        encoder.setFragmentBytes(&region, length: MemoryLayout.size(ofValue: region), index: 0)
        encoder.setFragmentTexture(source, index: 0)
        encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
        encoder.endEncoding()
        return true
    }
}
