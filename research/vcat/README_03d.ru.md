# VCAT 0.3d — Persistent Context Memory (research preview)

Не заменяет VECTRA SDK, не является исправлением исходной рекуррентной динамики. Отдельная замороженная базовая модель `.vectra` + обучаемый sidecar `.npz` с SHA-256 привязкой к исходному чекпоинту. Никаких внешних запросов, поиска готового ответа, Transformer или autograd. Использует нормированный гистограммный вектор байтов и знаковый хэш 2/3-грамм UTF-8 запроса; фиксированное представление, 512 признаков по умолчанию. Два локально обучаемых линейных readout (первый байт/продолжение), добавляющих логиты к исходным. 266240 дополнительных FP32 весов (~1.016 MiB); оригинальные веса не меняются. Это диагностическая гипотеза с лексическими признаками; успешное распознавание меток не доказывает семантическое понимание или обучение длинных зависимостей внутри ядра. Градиент только локальный на readout, без BPTT. Дополнительная стоимость вычислений не измерена. Предыдущие CUDA/AVX2 ядра не изменены. Для этого прототипа используется NumPy CPU, кэш teacher-forced логитов ограничен 256 MiB по оценке полезных массивов (не гарантия общего RSS), не рассчитан на большой корпус. Нет resume, soft targets игнорируются. На больших моделях потребуется другой способ хранения/обучения памяти. Валидация используется для выбора лучшей эпохи; отдельные 32 stress-примера не участвуют в выборе. Для русского корпуса сравнение на validation — исследовательское, не независимый итоговый тест.

## Windows PowerShell (установленный VCAT 0.3c)

```powershell
cd D:\Gudex\AI\VECTRA-local
$python = ".\.venv\Scripts\python.exe"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
& $python -u -m unittest discover -s research/vcat -p "test*.py" -v
$probeBest = (Get-Content vcat_runs/context_probe_v01/best_checkpoint.json -Raw | ConvertFrom-Json).checkpoint
$probeBase = "vcat_runs/context_probe_v01/$probeBest"
& $python -u research/vcat/context_memory.py train --checkpoint $probeBase --data vcat_data/context_probe_v01.jsonl --epochs 100 --batch 8 --lr 2 --out vcat_runs/context_memory03d
& $python -u research/vcat/context_memory.py probe --checkpoint $probeBase --memory vcat_runs/context_memory03d/best.memory.npz --out context_memory03d.json
$ruBest = (Get-Content vcat_runs/chatgpt_ru_v03_native/best_checkpoint.json -Raw | ConvertFrom-Json).checkpoint
$ruBase = "vcat_runs/chatgpt_ru_v03_native/$ruBest"
& $python -u research/vcat/context_memory.py train --checkpoint $ruBase --data vcat_data/teacher_ru_v03.jsonl --epochs 20 --batch 8 --lr 0.3 --out vcat_runs/context_memory_ru03d
& $python -u research/vcat/context_memory.py language_eval --checkpoint $ruBase --memory vcat_runs/context_memory_ru03d/best.memory.npz --data vcat_data/teacher_ru_v03.jsonl --samples 5 --out language_context03d.json
& $python -u research/vcat/context_memory.py chat --checkpoint $ruBase --memory vcat_runs/context_memory_ru03d/best.memory.npz --prompt "Что такое Луна?"
```

Логи обновляются на этапе кэширования каждые 32 записи и после каждой эпохи. Не запускайте повторно с тем же `--out`, выбирайте новую папку. В `probe` counterfactual CE относится к исходной метке; `both_counterfactual_correct` проверяет правильность обоих ответов при смене метки. Цель: >=87.5% full_vocab_accuracy на validation и >=75% both_counterfactual_correct на stress; сравнить с базой. Для языка проверить correct CE ниже shuffled/empty CE, отдельно первый байт и примеры генерации; качество не обещано. На локальном CPU 7 новых тестов PASS, 1 SDK SKIP; оригинальный SDK и CUDA здесь недоступны. `context_fixture_results.json` получен реальным запуском Nano-shaped fixture с NativeCPU AVX2, 20 эпох базового ядра и 100 эпох sidecar, не официальный SDK. `experiment_context_fixture.py` воспроизводит этот тест при установленной библиотеке `VCAT_NATIVE_LIB`. Следующий шаг — рекуррентное credit assignment и компактное обучаемое представление контекста (а не просто расширение словаря или числа эпох).
