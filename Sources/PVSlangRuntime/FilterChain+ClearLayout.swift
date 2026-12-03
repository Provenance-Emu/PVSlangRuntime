import Foundation

extension FilterChain {
    static func clearTextureLayout(width: Int, height: Int, bytesPerPixel: Int,
                                   maxBufferLength: Int) -> (bytesPerRow: Int, bytesPerImage: Int)? {
        guard width > 0, height > 0, bytesPerPixel > 0, maxBufferLength > 0 else { return nil }
        let row = width.multipliedReportingOverflow(by: bytesPerPixel)
        guard !row.overflow else { return nil }
        let image = height.multipliedReportingOverflow(by: row.partialValue)
        guard !image.overflow, image.partialValue <= maxBufferLength else { return nil }
        return (row.partialValue, image.partialValue)
    }
}
