"use strict";
// Pure geometry shared by the offline viewer and executable phantom tests.
globalThis.FmriprepSlice = (() => {
    const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
    function index(voxel, shape) {
        return voxel[0] + shape[0] * (voxel[1] + shape[1] * voxel[2]);
    }
    function toWorld(voxel, affine) {
        return [0, 1, 2].map(i => affine[i][3] + affine[i][i] * voxel[i]);
    }
    function toVoxel(world, affine, shape) {
        return [0, 1, 2].map(i => clamp(Math.round((world[i] - affine[i][3]) / affine[i][i]), 0, shape[i]-1));
    }
    function axes(plane) {
        return [0, 1, 2].filter(axis => axis !== plane);
    }
    function pixelToVoxel(plane, x, y, current, shape) {
        const [horizontal, vertical] = axes(plane);
        const voxel = current.slice();
        voxel[horizontal] = clamp(Math.floor(x), 0, shape[horizontal]-1);
        voxel[vertical] = clamp(shape[vertical]-1-Math.floor(y), 0, shape[vertical]-1);
        return voxel;
    }
    function voxelToPixel(plane, voxel, shape) {
        const [horizontal, vertical] = axes(plane);
        return [voxel[horizontal]+0.5, shape[vertical]-voxel[vertical]-0.5];
    }
    return {index, toWorld, toVoxel, axes, pixelToVoxel, voxelToPixel, clamp};
})();
