# VCAT 0.3b — Native CPU / AVX2 preview

Патч накладывается на VCAT 0.3a. Не заменяет SDK, старые датасеты, чекпоинты и конфигурации. Нативное ядро реализует маршрутизацию, recurrent group forward, локальный Code SGD и кредит embedding на активных строках. Выходная голова и применение embedding остаются в Torch CPU. Поддержка ограничена FP32, binary Code SGD, frozen topology, one reasoning step, vocab=260, без APMU и usage balance. Не поддерживает CUDA; Packed остаётся рабочим режимом CUDA. Нет глобального backpropagation. Математическая близость с Packed проверена на коротком корпусе; побитовая идентичность не гарантируется. Все веса после эпохи проверяются и экспортируются оригинальным SDK, при ошибке сохраняется предыдущий checkpoint. Нативный интерфейс рассчитан на внутренний контролируемый цикл, не для вызова с произвольными указателями.

## Windows (PowerShell, из корня проекта)

Нужен CMake 3.18+ и компилятор C++17 (Visual Studio Build Tools с Desktop development with C++). Вариант AVX2 подходит для Ryzen 7 1700; для старых CPU используйте OFF и отдельную директорию сборки. DLL собирается локально, бинарник Linux не распространяется.

```powershell
$python = '.\.venv\Scripts\python.exe'
cmake -S research/vcat/native_cpu -B build/vcat-native-avx2 -A x64 -DVCAT_AVX2=ON
cmake --build build/vcat-native-avx2 --config Release
$env:VCAT_NATIVE_LIB = (Get-ChildItem build/vcat-native-avx2 -Recurse -Filter vcat_native_cpu.dll | Select-Object -First 1).FullName
if (-not $env:VCAT_NATIVE_LIB) { throw 'Native DLL not found' }
Remove-Item Env:VCAT_RUNTIME_BATCH -ErrorAction SilentlyContinue
$env:VCAT_ENGINE = 'packed'
& $python -m unittest discover -s research/vcat -p 'test*.py' -v
& $python -u research/vcat/benchmark_native.py --threads 4 --batches 8,16,32 --repeats 3 --out benchmark03b_cpu.json
```

Если CMake использует Ninja, вместо `-A x64` нужен x64 Developer PowerShell с `-G Ninja -DCMAKE_BUILD_TYPE=Release` и свежая директория сборки. Не смешивайте разные генераторы в одном каталоге.

Бенчмарк сравнивает одинаковые начальные параметры, порядок записей, batch, alpha и число обучаемых байтов. По умолчанию использует прежний RU 0.2 и реальный SDK Nano. `--fixture` только для автономного теста, не для основного сравнения. Отчёт содержит медиану повторов, CE, точность, число обновлений и максимальное расхождение весов. Разный batch меняет число обновлений и качество; не следует выбирать его только по B/s.

## Обучение

```powershell
$env:VCAT_ENGINE = 'native'
$env:VCAT_CPU_THREADS = '4'
& $python -u research/vcat/monitor.py train --data vcat_data/teacher_ru_v03.jsonl --device cpu --profile nano --batch 16 --epochs 4 --alpha 0 --out vcat_runs/chatgpt_ru_v03_native
```

Если native медленнее Packed или проверка не прошла, установите `$env:VCAT_ENGINE='packed'` и используйте другую папку результатов. Не используйте --resume для старого корпуса с новым датасетом. Старый лучший чекпоинт RU 0.2 сохраняется отдельно. Новый корпус: 278 примеров (238 train / 40 val), 35517 обучающих и 5647 проверочных байтовых целей. Старые записи и split не изменены. 72 новых примера, включая контрастные вопросы и короткие ответы. Это небольшой синтетический корпус, не полноценное предобучение; тематические пересечения возможны. Не сравнивайте напрямую CE на разных validation наборах.

## Диагностика зависимости от вопроса

```powershell
$best = (Get-Content vcat_runs/chatgpt_ru_v03_native/best_checkpoint.json -Raw | ConvertFrom-Json).checkpoint
& $python -u research/vcat/evaluate_conditioning.py --checkpoint "vcat_runs/chatgpt_ru_v03_native/$best" --data vcat_data/teacher_ru_v03.jsonl --limit 28 --samples 5 --out conditioning03b.json
```

Сравниваются CE одних и тех же правильных ответов при правильном, переставленном и пустом вопросах. Положительная разница shuffled_minus_correct говорит о зависимости от вопроса в рамках этой метрики, но не доказывает понимание смысла. Отчёт сохраняет фактические примеры генерации. При отрицательной или почти нулевой разнице нужно исследовать механизм обучения контекста, а не только увеличивать epochs. Самостоятельная генерация пока не подтверждена как осмысленная.

## Локальная проверка

Linux AMD EPYC 9V74, Torch CPU 2.10.0: обе CMake Release сборки успешны. AVX2: 23 PASS / 4 SKIP (нет SDK, CUDA), portable: 7 PASS / 1 SKIP в новых тестах. Автономный Nano-shaped fixture, 32 записи RU 0.2, 2048 целей, 4 Torch threads, два повторения на режим: ускорение 3.46x / 3.42x / 3.16x для batch 8 / 16 / 32; максимум разницы весов 4.77e-7. Это не замеры Ryzen и не полный тест SDK. Windows/MSVC, CUDA и интеграционный экспорт checkpoint нужно проверить на ПК пользователя. Native CUDA, offload, большие модели и полноценный языковой корпус — отдельные будущие стадии.
