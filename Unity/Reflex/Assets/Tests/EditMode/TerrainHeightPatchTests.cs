using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using NUnit.Framework;
using UnityEngine;
using UnityEngine.Rendering;

namespace Reflex.Port.RxCore.Tests
{
    // A deformation patch must land in the GPU heightmap at the height the core gave it, whatever the device's heightmap format:
    // R16_UNorm (Direct3D, Metal, OpenGL core) or, on Vulkan, R8G8_UNorm with the low byte in r and the high byte in g.
    // Runs on the editor's own graphics API; -force-vulkan / -force-glcore pick one.
    public class TerrainHeightPatchTests
    {
        const int N = 64;             // grid samples per side (the heightmap is N + 1)
        const float Gain = 0.5f;
        const float Tolerance = 2f;   // in steps of 1/65535

        static Type Find(string name) => AppDomain.CurrentDomain.GetAssemblies()
            .Select(a => a.GetType(name)).First(t => t != null);

        static float Ground(int column, int row) => 40f + 12f * Mathf.Sin(column * 0.21f) + 9f * Mathf.Cos(row * 0.17f);

        [TestCase(0, 0, 32, 32)]
        [TestCase(32, 32, 32, 32)]
        [TestCase(10, 21, 7, 5)]      // smaller than the 32-sample upload: the margin is filled from the mirror
        [TestCase(0, 0, 64, 64)]
        public void PatchKeepsTheCoreHeightsInTheGpuHeightmap(int x0, int z0, int w, int h)
        {
            if (SystemInfo.graphicsDeviceType == GraphicsDeviceType.Null) Assert.Ignore("Needs a graphics device (run without -nographics)");
            if (!SystemInfo.supportsAsyncGPUReadback) Assert.Ignore("Needs GPU readback");

            var type = Find("Reflex.Port.OriginalWorld.OriginalTerrain");
            var infoType = Find("Reflex.Port.OriginalWorld.ReflexTerrainInfo");
            var patchType = Find("Reflex.Port.OriginalWorld.OriginalSimulation").GetNestedType("TerrainPatch");
            var go = new GameObject("Terrain height patch test");
            var material = new Material(Shader.Find("Universal Render Pipeline/Terrain/Lit"));
            Component component = null;
            TerrainData data = null;
            try
            {
                component = go.AddComponent(type);
                type.GetField("materialTemplate").SetValue(component, material);
                object info = Activator.CreateInstance(infoType);
                void Set(string field, object value) => infoType.GetField(field).SetValue(info, value);
                Set("samples", (uint)N); Set("stride", (uint)N); Set("spacing", 1f); Set("gain", Gain);
                Set("min_x", 0f); Set("min_z", 0f); Set("max_x", N - 1f); Set("max_z", N - 1f);
                var expected = new float[N * N];
                for (int r = 0; r < N; r++) for (int c = 0; c < N; c++) expected[r * N + c] = Ground(c, r);
                type.GetMethod("Build", new[] { infoType, typeof(float[]), typeof(float[]) })
                    .Invoke(component, new object[] { info, expected.Clone(), null });
                data = go.GetComponentInChildren<Terrain>().terrainData;
                float min = (float)type.GetProperty("HeightMin").GetValue(component);
                float size = (float)type.GetProperty("HeightSize").GetValue(component);

                string device = $"{SystemInfo.graphicsDeviceType}, heightmap {Terrain.heightmapRenderTextureFormat}";
                TestContext.WriteLine($"{device}, {SystemInfo.graphicsDeviceName}");
                AssertHeights(data, expected, min, size, device + ", as built by SetHeights");

                var heights = new float[w * h];
                for (int r = 0; r < h; r++)
                    for (int c = 0; c < w; c++)
                        heights[r * w + c] = expected[(z0 + r) * N + x0 + c] += (r + c) % 2 == 0 ? Gain : -Gain;   // a full-depth rut
                object patch = Activator.CreateInstance(patchType);
                void SetPatch(string field, object value) => patchType.GetField(field).SetValue(patch, value);
                SetPatch("x0", x0); SetPatch("z0", z0); SetPatch("w", w); SetPatch("h", h); SetPatch("heights", heights);
                type.GetMethod("ApplyPatch").Invoke(component, new[] { patch });
                AssertHeights(data, expected, min, size, device + ", after the patch");
            }
            finally
            {
                // Release uses the deferred Destroy (play mode): own the objects here, as TerrainMaterialLifecycleTests does.
                RenderTexture.active = null;   // (Graphics.Blit leaves its target active)
                if (component)
                {
                    object Private(string field) => type.GetField(field, BindingFlags.NonPublic | BindingFlags.Instance).GetValue(component);
                    var scratch = (Dictionary<long, (Texture2D cpu, RenderTexture gpu)>)Private("heightScratch");
                    foreach (var t in scratch.Values) { UnityEngine.Object.DestroyImmediate(t.cpu); t.gpu.Release(); UnityEngine.Object.DestroyImmediate(t.gpu); }
                    scratch.Clear();
                    foreach (string field in new[] { "terrain", "data", "runtimeMaterial" })
                        type.GetField(field, BindingFlags.NonPublic | BindingFlags.Instance).SetValue(component, null);
                }
                UnityEngine.Object.DestroyImmediate(go);
                if (data) UnityEngine.Object.DestroyImmediate(data);
                UnityEngine.Object.DestroyImmediate(material);
            }
        }

        // Both formats hold 16 bits per texel: a little-endian ushort is the R16 value, and r + 256 g of an RG16 texel, which is
        // what UnpackHeightmap reads. Unity stores a normalized height h as h * 32766 / 65535.
        static void AssertHeights(TerrainData data, float[] expected, float min, float size, string when)
        {
            var request = AsyncGPUReadback.Request(data.heightmapTexture, 0);
            request.WaitForCompletion();
            Assert.IsFalse(request.hasError, "heightmap readback");
            var texels = request.GetData<ushort>();
            int res = data.heightmapResolution;
            Assert.AreEqual(res * res, texels.Length, "16 bits per heightmap texel");
            float worst = -1f; string where = "";
            for (int r = 0; r < N; r++)
                for (int c = 0; c < N; c++)
                {
                    float want = (expected[r * N + c] - min) / size * 32766f, got = texels[(N - 1 - r) * res + c];
                    if (Mathf.Abs(got - want) <= worst) continue;
                    worst = Mathf.Abs(got - want);
                    where = $"column {c}, row {r}: height {min + got / 32766f * size:F2}, expected {expected[r * N + c]:F2}";
                }
            TestContext.WriteLine($"{when}: largest error {worst:F2} / 65535 ({where})");
            Assert.That(worst, Is.LessThanOrEqualTo(Tolerance), $"{when}: {where}");
        }
    }
}
