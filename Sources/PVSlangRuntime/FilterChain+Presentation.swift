import Foundation

extension FilterChain {
    /// How the last shader pass is presented.
    public enum FinalBlitPolicy: Sendable {
        /// Render directly when the last pass matches the attachment and needs no separate blit.
        case automatic
        /// Use the final blit when the last pass needs an intermediate target.
        /// Grade and HDR transfer affect only frames that use the blit.
        case whenPassRequiresBlit
        /// Always present through the runtime blit for transfer, grade, sampling and orientation.
        case always
    }

    /// Transfer for shader output into an RGBA16Float drawable.
    public enum HDROutput: Sendable {
        /// Convert gamma-encoded output to linear and multiply by the EDR paper-white scale.
        case boosted
        /// Convert gamma-encoded output to linear at reference white.
        case linear
    }

    /// Sampling for the final blit and shader passes without explicit filtering.
    public enum Sampling: Sendable {
        case nearest
        case linear
    }

    /// The clamped brightness multiplier and gamma used by the runtime blit.
    public struct VideoGrade: Equatable, Sendable {
        public let brightness: Float
        public let gamma: Float

        public init(brightness: Float = 1, gamma: Float = 1) {
            self.brightness = brightness.isFinite ? min(max(brightness, 0.25), 2) : 1
            self.gamma = gamma.isFinite ? min(max(gamma, 0.5), 3) : 1
        }
    }

    /// Debug and compatibility controls set by the renderer or its preferences adapter.
    public struct Diagnostics: Sendable {
        public var logOnce = true
        public var forceBGRA8 = false
        public var forceOffscreenLastPass = false
        public var forcePreviousOutputAtBindingZero = false
        public var mapSourceSemantics = false
        public var forceFirstBindingChecker = false
        public var forceAllCheckers = false
        public var useSourceAtUnboundFirstPassBindingZero = true
        public var usePreviousOutputAtUnboundBindingZero = true

        public init() {}
    }
}
