/**
 * WebGPU's flag values, as numbers. The globals they come from
 * (`GPUBufferUsage`, `GPUTextureUsage`, `GPUShaderStage`, `GPUMapMode`) exist
 * only in a browser, and Split RC's files are also loaded in Node: the
 * storage-buffer count (`packages/gi/test/storage-buffers.test.ts`) makes
 * every pipeline on a fake device there. Only the flags Split RC uses are
 * listed; the values are fixed by the WebGPU specification.
 */

export const GPU_BUFFER_USAGE = { MAP_READ: 0x1, COPY_SRC: 0x4, COPY_DST: 0x8, UNIFORM: 0x40, STORAGE: 0x80 } as const;

export const GPU_TEXTURE_USAGE = { COPY_SRC: 0x1, TEXTURE_BINDING: 0x4, STORAGE_BINDING: 0x8 } as const;

export const GPU_SHADER_STAGE = { COMPUTE: 0x4 } as const;

export const GPU_MAP_MODE = { READ: 0x1 } as const;
