# oraculo — Roadmap

## Fase 0: Fundación ✅
- [x] Estructura de directorios y CMakeLists.txt
- [x] Tipos core (ResourceSnapshot, ModelMetrics, OptimizationPlan)
- [x] Skill interface + 4 implementaciones (Quantization, Pruning, MemoryAlloc, Profiling)
- [x] Agent base + 4 agentes (Metric, Loading, Inference, Optimization)
- [x] MemoryManager + HardwareMonitor + ModelSpecs + ResourceLimits
- [x] Orchestrator + DecisionEngine + WorkflowGraph
- [x] 26 tests unitarios pasando
- [x] README con diagrama Mermaid

## Fase 1: Núcleo Real ✅

### 1.1 Sensores de Hardware Reales
- [x] macOS sysctl (RAM total), Mach host_statistics64 (RAM disponible), host_cpu_load_info (CPU%)
- [x] Linux `/proc/meminfo` y `/proc/stat`
- [x] IOKit para detección de GPU Apple Silicon (AGXAccelerator) y discretas (IOPCIDevice)
- [x] Detección automática de dispositivos disponibles
- [x] Polling periódico con retro-alimentación al Orchestrator
- [x] GPU utilization (IOKit PerformanceStatistics — GPU Core Utilization en macOS)
- [ ] Monitoreo de temperatura y power (si sensors disponibles)

### 1.2 Engine de Inferencia Real
- [x] Integración con `llama.cpp` (GGUF/GGML) via API C (`llama.h`)
- [x] Wrapper `ModelBackend`: `load()`, `infer()`, `unload()`, `metrics()`
- [x] Parser de headers GGUF (arquitectura, params, contexto, precisión)
- [x] **GPU offloading real via Metal** (`n_gpu_layers = -1` en llama.cpp, auto-detect)
- [x] Sampling avanzado (temperature 0.8, top-k 40, top-p 0.9, greedy)
- [x] KV-cache management y contextos mayores a 2048 (4096 default, configurable hasta n_ctx)

### 1.3 Parser de Configuración Real
- [x] JSON parser bundled sin dependencias externas
- [x] `Config::load()` con validación y defaults
- [x] Soporte YAML (vía yaml-cpp, auto-detecta extensión .yaml/.yml, compilación condicional)

### 1.4 Observabilidad Básica
- [x] Callbacks de resources/metrics funcionales
- [x] Logging estructurado básico (niveles: debug/info/warn/error, header-only Logger con timestamp y archivo:línea)

---

**Entregable F1:** `oraculo` puede cargar un modelo GGUF local, medir RAM real, y decidir si necesita cuantización.

## Fase 1.5: Optimización Real ✅

### 1.5.1 Quantización Real
- [x] Llamar a `llama_model_quantize()` de llama.cpp para convertir GGUF de FP16 a Q4_K_M, Q5_K_M, Q8_0, etc.
- [x] SkillQuantization modificado para ejecutar quantización sobre el archivo real
- [ ] Verificación post-quant: el modelo reducido realmente carga y corre (requiere modelo real)
- [ ] Bench: comparar perplexity y velocidad pre/post quant (requiere modelo real)

### 1.5.2 Offloading Inteligente a GPU
- [x] `LlamaBackend::offload_layers(n)` real con reload del modelo
- [x] `compute_optimal_gpu_layers()`: cálculo según model_size, total_layers, vram_available
- [x] Auto-detección: `n_gpu_layers = -1` en default → Metal auto en Apple Silicon
- [x] `OptimizationType::LayerOffload` + `OptimizationPlan::n_gpu_layers`
- [x] `DecisionEngine` propone offloading cuando GPU está disponible y no se usa
- [x] `Orchestrator::applyOptimization()` maneja LayerOffload directamente vía LoadingAgent
- [ ] Soporte CUDA en NVIDIA (`ggml-cuda` — compilación condicional)

### 1.5.3 GPU Utilization Monitoring
- [x] macOS: IOKit `PerformanceStatistics.GPU Core Utilization` desde AGXAccelerator
- [x] Linux/NVIDIA: NVML `nvmlDeviceGetUtilizationRates()` vía `ORACULO_CUDA`
- [x] `gpu_utilization` real en `ResourceSnapshot` (ya no es 0.0)
- [x] `readGPUUtilization()` cross-platform: macOS (IOKit) / Linux (NVML) / fallback (0.0)

### 1.5.4 Bucle de Retroalimentación (Feedback Loop)
- [x] `OptimizationRecord` struct con type, model, expected vs actual reduction, latencia
- [x] `DecisionEngine::recordOutcome()` — mide resultado real post-optimización
- [x] `adaptiveMemoryReduction()` — blend 30% default + 70% promedio histórico
- [x] `isRedundant()` — detecta ciclos: si 2 de últimas 3 veces falló, no repetir
- [x] `evaluateConstraints()` y `decide()` integrados con feedback: evitan optimizaciones redundantes
- [x] `Orchestrator::applyOptimization()` captura before/after y llama a recordOutcome()
- [ ] Medición de perplexity pre/post quant (requiere benchmark con dataset)

---

**Entregable F1.5:** `oraculo` puede cargar un modelo que no entra en RAM, quantizarlo realmente a 4 bits via llama.cpp, offloadear capas a GPU, y verificar que la optimización funcionó.

## Fase 2: Producto Mínimo ✅

### 2.1 Model Hub ✅
- [x] Autodownload de modelos desde HuggingFace
- [x] Caché local con índice (`~/.cache/oraculo/models/index.json`)
- [x] Verificación de integridad (SHA256 via CommonCrypto/OpenSSL/shasum)
- [x] Auditoría con whitelist de 18 fuentes confiables
- [x] Validación de header GGUF

### 2.2 CLI Completa ✅
- [x] `oraculo model list` — lista modelos cacheados
- [x] `oraculo model download <id> <file>` — descarga desde HuggingFace
- [x] `oraculo model audit [id]` — audita integridad y fuente
- [x] `oraculo optimize` — pipeline automático con feedback loop
- [x] `oraculo benchmark <model.gguf> [--iterations N] [--csv]` — profiling por capa
- [ ] `oraculo serve --port 8080` (API REST)
- [ ] `oraculo interactive` (REPL)

### 2.3 Pipeline Automático ✅
- [x] `MetricAgent` → mide RAM/VRAM real
- [x] `DecisionEngine` → propone plan óptimo (con feedback adaptativo)
- [x] `OptimizationAgent` → ejecuta quant/pruning según plan
- [x] Ciclo continuo hasta que el modelo quepa (hasta 5 iteraciones)

### 2.4 Benchmarks ✅
- [x] Per-layer profiling (latencia, memoria estimada)
- [x] Reportes CSV exportables
- [x] Desglose por capa (embedding, transformer blocks, output)

---

**Entregable F2:** `oraculo` puede agarrar cualquier modelo de HuggingFace, analizar si entra en RAM, y optimizarlo automáticamente.

## Fase 3: Producción (en progreso)

### 3.1 Ejecución Paralela ✅
- [x] Agentes concurrentes via `std::jthread`
- [x] Kahn's algorithm para resolución de dependencias en paralelo
- [x] Manejo de agentes bloqueados (no interrumpe el pipeline)
- [x] `oraculo workflow --parallel`

### 3.2 CUDA Kernels
- [ ] Quantización INT8/FP16 on-device (CUDA)
- [ ] Pruning basado en importancia con kernels optimizados
- [ ] Memory compaction en GPU

### 3.3 Plugin System
- [ ] Skills cargables via shared library (`.so`/`.dylib`)
- [ ] Interfaz versionada para terceros
- [ ] Hot-reload de skills

### 3.4 Dashboard
- [ ] Métricas en tiempo real via Prometheus endpoint
- [ ] Visualización con Grafana
- [ ] Logs estructurados (JSON) para ingestión

### 3.5 Model Hub Avanzado
- [ ] Búsqueda en HuggingFace desde CLI
- [ ] Descarga automática de múltiples archivos (tokenizer, config)
- [ ] Caché compartido entre sesiones con locks

---

**Entregable F3:** Sistema listo para deploy en servidores con GPUs, monitoreado y extensible.

## Timeline estimado

| Fase | Estado | Dependencias |
|------|--------|--------------|
| F0   | ✅ Completado | — |
| F1   | ✅ Completado | — |
| F1.5 | ✅ Completado | F1 |
| F2   | ✅ Completado | F1.5 |
| F3   | 🔄 En progreso (3.1 ✅) | F2 |
