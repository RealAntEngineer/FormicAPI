# FormicAPI

[![](https://jitpack.io/v/RealAntEngineer/FormicAPI.svg)](https://jitpack.io/#RealAntEngineer/FormicAPI)

FormicAPI is a Java library that serves as a base for math-heavy and simulation-based code. It provides:

- Parallel and HPC computing building blocks
- Utilities such as unit formatting
- Equations of state
- Multiblock structures

The math part lives in a standalone `core` artifact that is **Minecraft-free**, so you can use it in any Java project.

## Artifacts

You can depend on either the whole library or only the Minecraft-free core.

| Artifact | Description |
|---|---|
| `FormicAPI` (all) | The full library, including the Minecraft-dependent parts (multiblock structures, etc.). Use it for Minecraft mods. |
| `core` | The Minecraft-free math library, with minimal dependencies. Use it in any Java project. |

## Installation

FormicAPI is published through [JitPack](https://jitpack.io/#RealAntEngineer/FormicAPI). Replace `<VERSION>` with a release tag or branch name (see the badge above for the latest).

**Gradle**

```groovy
repositories {
    maven { url 'https://jitpack.io' }
}

dependencies {
    // Full library (Minecraft mods)
    implementation 'com.github.RealAntEngineer:FormicAPI:<VERSION>:all'

    // Or, Minecraft-free core only
    implementation 'com.github.RealAntEngineer:FormicAPI:<VERSION>:core'
}
```

**Maven**

```xml
<repositories>
    <repository>
        <id>jitpack.io</id>
        <url>https://jitpack.io</url>
    </repository>
</repositories>

<!-- Full library (Minecraft mods) -->
<dependency>
    <groupId>com.github.RealAntEngineer</groupId>
    <artifactId>FormicAPI</artifactId>
    <version><VERSION></version>
</dependency>

<!-- Or, Minecraft-free core only -->
<dependency>
    <groupId>com.github.RealAntEngineer.FormicAPI</groupId>
    <artifactId>core</artifactId>
    <version><VERSION></version>
</dependency>
```

## Usage

<!-- Add a short example for each main feature. -->

### Parallel computing

```java
// TODO
```

### Units formatting

```java
// TODO
```

### Equations of state

```java
// TODO
```

### Multiblock structures

```java
// TODO
```

## Requirements

- JDK 21
- `core`: no Minecraft required
- Full library: Minecraft versions 1.20.1 forge or 1.21.1 neoforge depending on your target version (see [Branch Structure](CONTRIBUTING.md#branch-structure))

## Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) first, including the CLA and the LLM and code generation policy.

## License

<MIT>. See [LICENSE](LICENSE.txt).
## Reporting Bugs

Please [open an issue](https://github.com/RealAntEngineer/FormicAPI/issues)

---
Created with the help of Claude Sonnet 5.5