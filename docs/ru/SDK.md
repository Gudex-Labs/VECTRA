# Руководство по SDK

[English](../en/SDK.md) · [Архитектура](ARCHITECTURE.md) · [Бенчмарки](BENCHMARKS.md)

## Установка и проверка

Понадобятся локальная рабочая копия и Python 3.11 или новее. Единственная обязательная сторонняя зависимость — NumPy. Команды PowerShell рассчитаны на стандартную пользовательскую установку Python 3.14. При другом расположении укажите свой интерпретатор в `$pythonBase`. Запускайте из корня проекта.

```powershell
$pythonBase = Join-Path $env:LOCALAPPDATA 'Programs/Python/Python314/python.exe'
& $pythonBase -m venv .venv
$python = (Resolve-Path .venv/Scripts/python.exe).Path
& $python -m pip install .
& ./.venv/Scripts/vectra.exe doctor
& ./.venv/Scripts/vectra.exe inspect-config --profile nano --tokens 32
& ./.venv/Scripts/vectra.exe smoke --profile debug
```

Для установки из локального каталога wheel используйте `--no-index --find-links`. Опции `torch` и `research` добавляют зависимость Torch. Используйте окружение со сборкой Torch для нужного CPU или GPU. На Windows Pascal проверен с Python 3.11 и Torch 2.7.1+cu118. Индексы сборок приведены в официальной инструкции. [Архив версий PyTorch](https://pytorch.org/get-started/previous-versions/)

## Прямой проход и локальное обучение

`VectraConfig.profile` предлагает профили `debug`, `small` и `nano`. Для собственной конфигурации используйте `from_json` или `dataclasses.replace(...).validate()`. Ширина должна делиться на число групп. `allow_updates=True` разрешает commit. По умолчанию CPU использует FP32. Эталонная ветка FP64 выбирается через `dtype="float64"`.

Пример создаёт модель, проверяет причинный проход, выполняет обновление, сохраняет состояние и продолжает обучение из чекпоинта.

```python
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from vectra import ByteTokenizer, VectraConfig, VectraModel

config = replace(VectraConfig.profile("debug"), allow_updates=True).validate()
model = VectraModel.initialize(config)
tokenizer = ByteTokenizer()
first, second, third = tokenizer.encode("abc")
state = model.initial_state(1)
logits, preview = model.forward_sequence([[first, second]], state, return_all_logits=True)
assert logits.shape == (1, 2, 260)
assert model.version == 0 and not state.hidden.any()

logits, state, proposal = model.propose_streaming_step([first], state, [second])
model.apply_update(proposal)
with TemporaryDirectory() as folder:
    checkpoint = Path(folder) / "example.vectra"
    model.save_checkpoint(checkpoint, include_state=True, state=state)
    restored, restored_state = VectraModel.load_checkpoint(checkpoint, return_state=True)
    np.testing.assert_array_equal(state.hidden, restored_state.hidden)
    logits, restored_state, proposal = restored.propose_streaming_step(
        [second], restored_state, [third]
    )
    restored.apply_update(proposal)
    assert restored.version == 2 and np.isfinite(logits).all()
```

Для шага ID имеют форму `[B]`, для последовательности — `[B,T]`. Логические маски совпадают с формой ID. PAD исключается всегда. Потоковое предложение принимает отдельную `target_mask`. Для явной трассы передайте `return_trace=True` в `forward_step` и используйте её в `propose_update` до следующего commit. Предложение привязано к экземпляру и его версии. Новый сеанс начинает новое состояние. Метод `state.reset(mask)` сбрасывает выбранные строки на месте.

При включении APMU сумма размеров ключа и значения должна помещаться в ширину модели. Для изолированных экспериментов доступны `vectra.memory.apmu.write` и `read`.

```python
from dataclasses import replace

from vectra import VectraConfig, VectraModel
from vectra.config import MemoryConfig

memory = MemoryConfig(enabled=True, key_size=4, value_size=4, protection=True)
model = VectraModel.initialize(replace(VectraConfig.profile("debug"), memory=memory))
before = model.initial_state()
_, after, _ = model.forward_step([65], before)
assert after.memory.shape == (1, 4, 4)
assert not before.memory.any() and after.memory.any()
```

## PyTorch на CPU и CUDA

Используйте `VectraModel.initialize(config, backend="torch", device="cpu")` или `device="cuda:0"`. Параметр `native=True` направляет вычисление кандидатных обновлений в eager Torch. При загрузке на Torch явно задайте `backend`, `device` и по необходимости `return_state=True`. В `$torchPython` укажите путь к интерпретатору существующего окружения Torch.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
& $torchPython -m vectra.cli smoke --profile debug --backend torch --device cpu
& $torchPython -m vectra.cli smoke --profile debug --backend torch --device cuda:0
```

Отдельное ядро Fused C++/CUDA требует совместимого CUDA Toolkit с NVCC и поддержки целевой архитектуры SM 6.1 в текущем CMake. Совместимость eager Torch CUDA проверена отдельно. [Подробности сборки CUDA](../en/NATIVE.md#fused-cuda)

## Сборка CPU-библиотек и AVX2

Нужны CMake, Visual Studio C++ Build Tools и Ninja. Проверенная конфигурация — Windows x64. Диспетчер AVX2 требует поддержки со стороны процессора и ОС.

```powershell
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
& (Join-Path $vs 'Common7/Tools/Launch-VsDevShell.ps1') -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
$ninja = Join-Path $vs 'Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe'
$native = [ordered]@{fused = 'stage02_4_speed'; recurrent = 'stage02_4_recurrent'; avx2 = 'stage02_4_avx2'}
foreach ($name in $native.Keys) {
    cmake -S "research/$($native[$name])/native" -B "build/native/$name" -G Ninja "-DCMAKE_MAKE_PROGRAM=$ninja" -DCMAKE_BUILD_TYPE=Release
    if ($LASTEXITCODE) { throw "Configure failed for $name" }
    cmake --build "build/native/$name"
    if ($LASTEXITCODE) { throw "Build failed for $name" }
}
$env:VECTRA_FUSED_CPU_LIB = (Resolve-Path build/native/fused/vectra_fused_cpu.dll).Path
$env:VECTRA_RECURRENT_CPU_LIB = (Resolve-Path build/native/recurrent/vectra_recurrent_cpu.dll).Path
$env:VECTRA_AVX2_CPU_LIB = (Resolve-Path build/native/avx2/vectra_avx2_cpu.dll).Path
& $python -B scripts/check_release.py --torch-device none
```

Fused C++ и Recurrent работают с NumPy FP32. AVX2 обслуживает также подходящие проверки конечности FP64. Для ускорения арифметики кандидатов FP32 ему требуется Fused CPU. Удаление соответствующих переменных окружения возвращает эталонные операции. Указывайте DLL из проверенного источника.

## Подготовка корпуса и байтовое обучение

Подготовьте два отдельных UTF-8 файла. В каждом нужно не менее удвоенного размера батча в байтах, верхняя граница — 16 МиБ. Разделяйте разрешённые материалы по документам, проверяйте совпадения и близкие дубликаты, сохраняйте отдельный тестовый набор для научной оценки. Пример создаёт временные синтетические файлы и выполняет 16 реальных шагов по 4 целевых байта с переносом состояния.

```powershell
& $python -B examples/tiny_byte_training.py
```

Для собственных UTF-8 файлов используйте команду из инструкции по корпусам. После прерывания повторите её с тем же каталогом и добавьте `--resume`. Сохраните хеши корпуса, полный бюджет, конфигурацию, версию NumPy и число потоков. `--stop-after` позволяет остановиться на определённом абсолютном шаге. `--compact` включает опциональный режим оценки памяти для последовательного NumPy-тренера. [Корпуса](CORPORA.md) · [Измерения](BENCHMARKS.md)

## Публичные интерфейсы

| Объект | Методы и поведение |
|---|---|
| `VectraConfig`, `MemoryConfig` | Профили, строгий JSON, валидация, аналитические `estimate` и `preflight`. `MemoryConfig` импортируется из `vectra.config`. |
| `VectraModel` | `initialize`, `initial_state`, `forward_step`, `forward_sequence`, `extract_features`, `generate`. Генерация возвращает новые ID и новое состояние. |
| Обновления | `propose_update`, `propose_streaming_step`, `apply_update`, `propose_rewire`, `apply_rewire`. |
| Сохранение и диагностика | `save_checkpoint`, `load_checkpoint`, `parameter_arrays`, `parameter_inventory`, `state_inventory`, `estimate_work`. Загрузка по умолчанию возвращает модель, опционально также сохранённое состояние. |
| `ModelState` | `clone`, `reset`, `to`, `arrays`, `nbytes`. Открытые массивы принадлежат вызывающему коду. |
| `ByteTokenizer` | `encode`, `decode`, `incremental`, `metadata`. Внешний токенизатор сверяется по SHA-256 словаря и специальным ID. |

## Диагностика и расширение

- **Ошибка импорта.** Выполните `python -m pip show vectra-sdk` тем же интерпретатором. Скрипты подготовки данных теперь находятся в `scripts/`.
- **Устройство или DLL недоступны.** Выполните `doctor` и `scripts/check_release.py`, проверьте сборку Torch и пути к явно выбранным библиотекам. Доступность eager CUDA и NVCC выводятся отдельно.
- **Превышен бюджет.** Выполните `inspect-config` с нужным профилем, устройством и числом токенов. Для диагностики уменьшите профили или батч. Учтите память удерживаемых предложений и запрошенных логитов.
- **Ошибка возобновления.** Сверьте команду с настройками `latest.json` и исходными файлами. Новому запуску нужен отдельный пустой каталог.
- **Новый исследовательский механизм.** Добавьте явную опцию или отдельный исследовательский драйвер. Сравните его с NumPy на одинаковых масках, входах и состоянии. Проверьте причинный порядок, отказ при невалидном кандидате, атомарность и восстановление из чекпоинта до запуска языковых экспериментов.
