# Sensor Fusion Transformer

Implementación modular en PyTorch de una arquitectura de fusión multimodal basada en el **Improved Transformer** (Wang et al., 2025) para señales biomecánicas (sEMG + cinemática articular), diseñada para ser extensible a múltiples sensores con distintas frecuencias de muestreo y libre de fuga de datos (*data leakage*).

---

## 1. Configuración y Requisitos del Entorno

### Sistema, Python y Kernel


| Componente | Requisito mínimo | Versión verificada en desarrollo |
| :--- | :--- | :--- |
| **Sistema Operativo** | Linux | `cachyos x86_64` |
| **Versión del Kernel (SO)** | N/A | `7.3.8-1`|
| **Versión de Python** | `>= 3.10` (requerido por sintaxis de tipado `X \| Y`) | `3.14.10` |

### Librerías y Paquetes Requeridos

| Paquete | Rol en el proyecto | Versión instalada |
| :--- | :--- | :--- |
| `torch` | Bloques neuronales, `Dataset`/`DataLoader` y entrenamiento | `2.15.0` |
| `numpy` | Manipulación matricial, particionado y ventanas deslizantes | `2.5.5` |
| `scipy` | Remuestreo polifásico (`resample_poly`) e interpolación *spline* | `1.18.1` |
| `pyyaml` | Lectura declarativa de `config/input_config.yaml` | `6.0.4` |

### Instalación y Ejecución en un Computador Nuevo

1. **Clonar el repositorio y crear el entorno virtual:**
   ```bash
   git clone https://github.com/juanesBalsero/sensor_fusion_transformer.git
   cd sensor_fusion_transformer
   python3 -m venv .venv
   source .venv/bin/activate   # En Windows: .venv\Scripts\activate
   ```

2. **Instalar dependencias:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Ubicar los datos:**
   Colocar los archivos pre-divididos de entrenamiento y prueba (`.txt`) en `data/` y verificar las rutas en `config/input_config.yaml` (`data.splits.train` y `data.splits.test`).

4. **Verificar el flujo implementado de punta a punta:**
   ```bash
   # Auditoría y verificación del pipeline de datos (Pasos 1 a 6)
   python -m src.data_pipeline.dataset

   # Verificación de dimensiones hasta el Input Layer
   python -m src.models.input_layer.input_layer

   # Diagnóstico de coherencia física, balance señal/PE y gradientes
   python -m tests.inspect_input_layer
   ```

---

## 2. Qué Está Implementado y Qué Falta

El proyecto sigue una estructura modular desacoplada por bloques. A continuación se detalla el estado real de cada módulo.

### Bloque 1: Configuración Declarativa (`config/`)
* **Implementado:**
  * [x] `config/input_config.yaml`: definición centralizada de rutas `train`/`test`, frecuencias originales por sensor (`fs_orig: 1024 Hz`) y objetivo común (`fs_target: 1000 Hz`), métodos de remuestreo y normalización por modalidad, `val_ratio: 0.10`, ventana deslizante (`L=32`, `stride=16`), `dataloader` (`batch_size=32`) e hiperparámetros del `InputLayer` (`d_model=64`, `dropout=0.2`).
* **Falta:**
  * [ ] Secciones de configuración para el `Transformer Encoder` (`n_heads`, `n_layers`, `d_ff`), cabezal de salida, definición de variable objetivo (`target` / horizonte de predicción `H`) e hiperparámetros de entrenamiento (`lr`, `epochs`, `optimizer`, `scheduler`).

### Bloque 2: Pipeline de Datos (`src/data_pipeline/`)
* **Implementado:**
  * [x] `loader.py`: carga multiarchivo/multifrecuencia para splits `train` y `test` separados, extracción de columnas por modalidad y auditoría estadística de señales (`NaN`/`Inf`, rangos, saltos máximos).
  * [x] `resampling.py`: sincronización a `fs_target = 1000 Hz` usando remuestreo polifásico (`poly`) para sEMG e interpolación *spline* para cinemática (`angle`).
  * [x] `splitting.py`: extracción cronológica estricta del tramo final `val_ratio` (`10%`) desde `train` manteniendo el `test` externo intacto (sin fuga de datos).
  * [x] `normalization.py`: `MinMaxSymScaler` (`[-1, 1]` para sEMG), `DivideConstantScaler` (`/180.0` para ángulos) y `ModalityNormalizer` ajustado exclusivamente sobre `train`, con reconstrucción `inverse_transform` verificada (`error ~ 3.8e-06`).
  * [x] `windowing.py`: segmentación por ventana deslizante (`L=32 ms`, `stride=16 ms`) aplicada de forma aislada sobre cada split (`2473` train / `273` val / `2099` test ventanas).
  * [x] `dataset.py`: `MultimodalWindowDataset`, construcción de `DataLoader` (mezclando solo `train`) y orquestador `run_data_pipeline()`.
* **Falta:**
  * [ ] Definición e integración de la variable objetivo `y` en `windowing.py` y `dataset.py`.
  * [ ] Persistencia de parámetros del normalizador (guardar/cargar estado de `ModalityNormalizer` para inferencia en producción).
  * [ ] Inspección y manejo de discontinuidades puntuales en datos crudos (ej. salto detectado de `4.16°` en `elbow_angle_deg` del archivo `test`).

### Bloque 3: Capa de Entrada Neural — Input Layer (`src/models/input_layer/`)
* **Implementado:**
  * [x] `concat.py` (`MultimodalConcat`): fusión determinista `(B, L, C_mod)` → `(B, L, C_total)` según `modality_order`.
  * [x] `embedding.py` (`LinearEmbedding`): proyección lineal entrenable `(B, L, 3)` → `(B, L, 64)` (`256` parámetros) con escalado opcional $\sqrt{d_{\text{model}}}$.
  * [x] `positional.py` (`SinusoidalPositionalEncoding`): codificación sinusoidal fija registrada como *buffer* no entrenable.
  * [x] `input_layer.py` (`TransformerInputLayer`): ensamblaje completo con `Dropout(0.2)` y método fábrica `from_config(cfg)`.

### Bloque 4: Transformer Encoder (`src/models/encoder/`)
* **Implementado:**
  * *(Sin módulos implementados todavía).*
* **Falta:**
  * [ ] Bloque de atención multicabeza (*Multi-Head Self-Attention*).
  * [ ] Red *Position-wise Feed-Forward* (FFN).
  * [ ] Capa `EncoderLayer` con conexiones residuales y `LayerNorm`.
  * [ ] Apilado `EncoderStack` configurable desde YAML.

### Bloque 5: Cabezal de Salida y Modelo Completo (`src/models/`)
* **Implementado:**
  * *(Sin módulos implementados todavía).*
* **Falta:**
  * [ ] Estrategia de agregación temporal (*pooling* o último paso temporal) y proyección de salida (*Regression / Prediction Head*).
  * [ ] Ensamblador `ImprovedTransformer` que conecte `InputLayer` → `EncoderStack` → `OutputHead`.

### Bloque 6: Entrenamiento, Evaluación e Inferencia (`src/training/`)
* **Implementado:**
  * *(Sin módulos implementados todavía).*
* **Falta:**
  * [ ] Bucle de entrenamiento y validación (`train.py`) con *early stopping* y guardado de *checkpoints*.
  * [ ] Script de evaluación en `test` (`evaluate.py`) con desnormalización (`inverse_transform`) y métricas físicas (RMSE, MAE, $R^2$, correlación).
  * [ ] Interfaz de inferencia en tiempo real para integración con el exoesqueleto.

### Bloque 7: Pruebas y Verificación (`tests/`)
* **Implementado:**
  * [x] `tests/inspect_input_layer.py`: diagnóstico completo de integridad de canales, aislamiento temporal, balance energético señal/PE (`ratio=0.49`), geometría de `PE`, comportamiento `train`/`eval` y flujo de gradientes.
* **Falta:**
  * [ ] Suite formal de pruebas unitarias e integración con `pytest` cubriendo `data_pipeline`, `input_layer`, prevención de fuga de datos y pruebas de escalabilidad al agregar nuevos sensores.
  * [ ] Congelar dependencias en `requirements.txt` o `pyproject.toml`.

---

## 3. Ramas de la Arquitectura e Integraciones

Este repositorio corresponde al módulo central de **fusión de sensores y estimación/predicción basada en Transformer**. Se articula con el resto del ecosistema del proyecto mediante las siguientes ramas/repositorios externos:

| Módulo / Rama de la Arquitectura | Rol / Responsabilidad | Relación con este repositorio | URL del Repositorio |
| :--- | :--- | :--- | :--- |
| **Adquisición y Preprocesamiento de Sensores** | Captura de señales crudas (Shimmer3 sEMG, IMU, encoders), filtrado inicial y exportación a `.txt` | **Entrada (Upstream):** genera los archivos crudos consumidos por `src/data_pipeline/loader.py` | `<PLACEHOLDER_URL_ADQUISICION_SENSORES>` |
| **Dataset y Protocolos Experimentales** | Almacenamiento versionado de ensayos, metadatos de sujetos y particiones `train`/`test` | **Entrada (Upstream):** provee los datos referenciados en `config/input_config.yaml` | `<PLACEHOLDER_URL_DATASET>` |
| **Fusión Multimodal — Transformer (Este Repo)** | Sincronización, normalización, ventaneo e inferencia con *Improved Transformer* | **Núcleo:** produce estimaciones/predicciones cinemáticas o de intención de movimiento | `<PLACEHOLDER_URL_ESTE_REPO>` |

### Contrato de Integración (Resumen)
* **Formato de entrada esperado:** archivos `.txt` numéricos sin encabezados por split (`train`/`test`), con columnas y frecuencia original declaradas por modalidad en `config/input_config.yaml`.
* **Formato interno actual (salida del `InputLayer`):** tensor `torch.float32` de forma `(Batch, L=32, d_model=64)` listo para el *Encoder*.
* **Formato de salida proyectado hacia control:** `Por definir`.
