package com.theoparis.rustmc;

import java.io.IOException;
import java.io.InputStream;
import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Random;
import org.bukkit.Material;
import org.bukkit.generator.ChunkGenerator;
import org.bukkit.generator.WorldInfo;
import org.jetbrains.annotations.NotNull;

public class RustChunkGenerator
    extends ChunkGenerator
    implements AutoCloseable {

    private Arena arena;
    private MethodHandle downcallHandle;
    private Path tempDir;

    public RustChunkGenerator() {
        this.arena = Arena.ofShared();

        String libraryName = "rustmc";
        if (System.getProperty("os.name").toLowerCase().contains("mac")) {
            libraryName = "librustmc.dylib";
        } else if (
            System.getProperty("os.name").toLowerCase().contains("linux")
        ) {
            libraryName = "librustmc.so";
        } else if (
            System.getProperty("os.name").toLowerCase().contains("windows")
        ) {
            libraryName = "rustmc.dll";
        }

        try {
            this.tempDir = Files.createTempDirectory("rustmc");
            Path nativeLibPath = tempDir.resolve(libraryName);

            InputStream is = RustChunkGenerator.class.getResourceAsStream(
                "/" + libraryName
            );
            if (is == null) {
                System.err.println(
                    "Native library not found in JAR: " + libraryName
                );
                throw new RuntimeException("Native library not found in JAR.");
            }
            Files.copy(is, nativeLibPath, StandardCopyOption.REPLACE_EXISTING);

            SymbolLookup symbolLookup = SymbolLookup.libraryLookup(
                nativeLibPath,
                arena
            );
            Linker linker = Linker.nativeLinker();

            MemorySegment simdFunc = symbolLookup
                .find("simplex2_simd_ffi")
                .orElseThrow(() -> new RuntimeException("Function not found"));
            FunctionDescriptor functionDescriptor = FunctionDescriptor.ofVoid(
                ValueLayout.ADDRESS,
                ValueLayout.ADDRESS,
                ValueLayout.ADDRESS
            );

            this.downcallHandle = linker.downcallHandle(
                simdFunc,
                functionDescriptor
            );
        } catch (IOException e) {
            throw new RuntimeException("Failed to copy native library", e);
        }
    }

    @Override
    public void generateNoise(
        @NotNull WorldInfo worldInfo,
        @NotNull Random random,
        int chunkX,
        int chunkZ,
        @NotNull ChunkData chunkData
    ) {
        try {
            for (int x = 0; x < 16; x++) {
                for (int y = 0; y < 16; y++) {
                    for (int z = 0; z < 16; z++) {
                        MemorySegment xp = arena.allocate(
                            ValueLayout.JAVA_FLOAT
                        );
                        MemorySegment zp = arena.allocate(
                            ValueLayout.JAVA_FLOAT
                        );
                        MemorySegment out = arena.allocate(
                            ValueLayout.JAVA_FLOAT
                        );

                        xp.set(ValueLayout.JAVA_FLOAT, 0, x);
                        zp.set(ValueLayout.JAVA_FLOAT, 0, z);

                        downcallHandle.invokeExact(xp, zp, out);

                        float noise = out.get(ValueLayout.JAVA_FLOAT, 0);

                        double amplitude = 1.0;
                        double height = noise * amplitude + 64.0;

                        if (y == 0) {
                            chunkData.setBlock(x, y, z, Material.BEDROCK);
                        } else if (y < height) {
                            chunkData.setBlock(x, y, z, Material.STONE);
                        } else if (y <= height + 2) {
                            chunkData.setBlock(x, y, z, Material.DIRT);
                        } else if (y <= height + 4) {
                            chunkData.setBlock(x, y, z, Material.GRASS_BLOCK);
                        }
                    }
                }
            }
        } catch (Throwable e) {
            throw new RuntimeException(e);
        }
    }

    @Override
    public void close() throws Exception {
        arena.close();
        Files.deleteIfExists(this.tempDir);
    }
}
