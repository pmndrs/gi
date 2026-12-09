// DDGI, the first GI technique built on the platform (docs/internal/design/ddgi.md).
// Published as `@pmndrs/gi/ddgi`.
export { DDGITechnique, type DDGIField, type LoadedField, type LoadFieldOptions } from './ddgi-technique.ts';
// What DDGITechnique.resetProbes takes (DV-12): offsets, states, or both.
export type { ProbeResetRequest } from './probe-reset.ts';
// Saved bakes (T5.2): the .ddgibake format, for hosts that read a file's header or catch its errors.
export {
    decodeSavedField,
    SAVED_FIELD_FORMAT_VERSION,
    SavedFieldError,
    type SavedFieldHeader,
    type SavedFieldLayout,
    type SavedFieldProblem,
} from './saved-field.ts';
export {
    DEFAULT_DDGI_SETTINGS,
    DEFAULT_WARM_UP_MAX_SECONDS,
    DEFAULT_WARM_UP_MIN_PASSES,
    DEFAULT_WARM_UP_PASSES,
    probeGrid,
    type DDGISettings,
    type DDGISettingsInput,
    type DDGIVolumeSettings,
    type ProbeGrid,
} from './settings.ts';
// Rotated volumes (DV-09): DDGIVolumeSettings.rotation is a unit quaternion; these turn points and boxes between world space and a volume's frame.
export { IDENTITY_ROTATION, inverseRotateVector, isIdentityRotation, rotateVector, type Quaternion } from './volume-frame.ts';
// Quality presets (docs/internal/design/m5-coverage.md §1): one word instead of thirty settings.
export {
    DDGI_PRESET_NAMES,
    ddgiPreset,
    isDDGIPresetName,
    recommendPreset,
    type DDGIPreset,
    type DDGIPresetName,
    type DDGIPresetSettings,
    type PresetAdapterInfo,
    type PresetAdapterLimits,
    type RecommendPresetHints,
} from './presets.ts';
// The type of DDGISettings.lightGroups, for hosts that build it.
export type { DDGILightGroups } from './light-groups.ts';
export { PROBE_HISTORY_WORD, PROBE_HISTORY_WORDS, PROBE_STATE, PROBE_STATE_LABELS, type DistanceFormat } from './layout.ts';
// DDGISettings.atlasPacking: how several volumes share the atlases' tiles (the tile pool, an experiment).
export type { AtlasPacking } from './volumes.ts';
// DDGISettings.irradianceStorage (DV-05): its formats, and the 10-bit encoding, for tools that read the atlas's texels.
export { decodeIrradiance10Bit, encodeIrradiance10Bit, IRRADIANCE_10BIT_RANGE, IRRADIANCE_ENCODING_GAMMA, type IrradianceFormat } from './layout.ts';
// The shading module renderers read (technique.shading), and its debug view ids.
export { DDGIShadingModule, DDGI_SHADING_ENTRY_POINTS, DDGI_SHADING_PARAMETER_NAMES } from './shading.ts';
export { DDGI_DEBUG_COLORS, DDGI_DEBUG_VIEW, DDGI_PROBE_IRRADIANCE_FUNCTION } from './wgsl/shading.ts';
// The one sampling function, for the shading module and engine-free test views: built for an atlas packing
// (DDGIField.atlasPacking), and DDGI_SAMPLE_WGSL for the default one.
export { DDGI_SAMPLE_WGSL, ddgiSampleWgsl } from './wgsl/sample.ts';
// The field as L2 SH per probe, three's convention (T5.3): the LightProbeGrid export's source.
export {
    exportIrradianceSH,
    fillInactiveProbes,
    l2CosineLobe,
    l2ShBasis,
    projectIrradianceToSH,
    shProjectionDirections,
    EXPORT_SH_DIRECTIONS,
    L2_SH_COEFFICIENTS,
    L2_SH_FLOATS_PER_PROBE,
    type ExportIrradianceSHOptions,
    type IrradianceSHGrid,
} from './irradiance-sh.ts';
