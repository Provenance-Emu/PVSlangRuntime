import CoreGraphics
import Foundation

public extension Compiled {
    /// A new size for one pass of a compiled shader (`Compiled.Shader.rescalingPasses`).
    struct PassRescale: Equatable, Sendable {
        /// The pass's position in `Compiled.Shader.passes`.
        public var index: Int
        /// The alias the pass must have, so a change written for one preset is not applied to
        /// another. `nil` accepts any pass.
        public var expectedAlias: String?
        public var scaleX: ShaderPassScale
        public var scaleY: ShaderPassScale

        public init(index: Int, expectedAlias: String? = nil, scaleX: ShaderPassScale, scaleY: ShaderPassScale) {
            self.index = index
            self.expectedAlias = expectedAlias
            self.scaleX = scaleX
            self.scaleY = scaleY
        }

        /// The same scale on both axes.
        public init(index: Int, expectedAlias: String? = nil, scale: ShaderPassScale) {
            self.init(index: index, expectedAlias: expectedAlias, scaleX: scale, scaleY: scale)
        }
    }
}

public extension Compiled.Shader {
    /// A copy of this shader with the listed passes rendered at other sizes. Nothing else changes.
    ///
    /// A preset sizes its passes for RetroArch, which gives a pass mipmaps when the preset asks
    /// (`mipmap_input`). `FilterChain` allocates none, so a pass that was written to read a small
    /// mip level reads single texels of a full-size target instead. A host that knows a preset can
    /// shrink those passes: each halving is the 2x2 average one mip level would have been.
    ///
    /// Returns `nil`, changing nothing, when an index is out of range or listed twice, or when a
    /// pass does not have the alias a change expects.
    func rescalingPasses(_ changes: [Compiled.PassRescale]) -> Compiled.Shader? {
        var passes = passes
        var seen = Set<Int>()
        for change in changes {
            guard passes.indices.contains(change.index), seen.insert(change.index).inserted else { return nil }
            let pass = passes[change.index]
            if let alias = change.expectedAlias, pass.alias != alias { return nil }
            passes[change.index] = Compiled.ShaderPass(
                index: pass.index, vertexSource: pass.vertexSource, fragmentSource: pass.fragmentSource,
                frameCountMod: pass.frameCountMod, scaleX: change.scaleX, scaleY: change.scaleY,
                filter: pass.filter, wrapMode: pass.wrapMode, format: pass.format, isFeedback: pass.isFeedback,
                buffers: pass.buffers, textures: pass.textures, alias: pass.alias
            )
        }
        return Compiled.Shader(passes: passes, parameters: parameters, luts: luts, historyCount: historyCount,
                               languageVersion: languageVersion)
    }
}
