# VCAT 0.3a — монитор и разреженный Torch Preview

Патч поверх VCAT 0.2. Базовый SDK: 66cbf98ab01ddbf1a68f2e545b445ebd15d2cc98. Не удаляйте существующие checkpoints или Qwen corpus. Распакуйте ZIP в корень VECTRA-local с заменой fast.py и vcat.py. Зависимости те же: numpy, torch, vectra-sdk.

## Проверки

```powershell
$python = '.\.venv\Scripts\python.exe'
Remove-Item Env:VCAT_ENGINE -ErrorAction SilentlyContinue
Remove-Item Env:VCAT_RUNTIME_BATCH -ErrorAction SilentlyContinue
& $python -m unittest discover -s research/vcat -p 'test*.py' -v
```

Ожидаем 19 тестов, включая проверки CUDA на вашей машине. В среде сборки 16 PASS, 3 SKIP (SDK CPU/CUDA и sparse CUDA). Проверены синтаксис, математическое соответствие sparse/packed на малом примере, монитор и корпус. Полный интеграционный прогон и производительность на ПК не проверены.

## Новый русскоязычный эксперимент

```powershell
$env:VCAT_CPU_THREADS='4'
$env:VCAT_ENGINE='packed'
& $python -u research/vcat/monitor.py train --data vcat_data/teacher_ru_v02.jsonl --device cpu --profile nano --batch 16 --epochs 10 --alpha 0 --out vcat_runs/chatgpt_ru_v02
```

Начинает независимый эксперимент с нуля. Старый Qwen не перезаписывается. `--resume` допустим только с теми же настройками, датасетом и папкой; не меняйте batch, device/runtime batch или engine при сравнении. Для продолжения с завершенной эпохи добавьте `--resume` и увеличьте `--epochs`. Прогресс показывает наблюдаемые целевые байты включая EOS, ETA относится к текущей фазе и не гарантирует время всей сессии. Логи: monitor.jsonl, report.json; best_checkpoint.json хранит минимальную validation CE, включая начальную модель. При остановке сохраняется последняя завершенная эпоха; прогресс незавершенной эпохи теряется. NVIDIA-SMI показывает память всего устройства, а не только процесса; при недоступности отображается Torch allocated.

```powershell
$best = (Get-Content vcat_runs/chatgpt_ru_v02/best_checkpoint.json -Raw | ConvertFrom-Json).checkpoint
& $python -u research/vcat/vcat.py chat --checkpoint "vcat_runs/chatgpt_ru_v02/$best" --prompt 'Что такое Луна?' --temperature 0.3
```

206 уникальных запросов: 178 train, 28 val. 64 русских примера из предыдущего авторского набора и 142 новых. Мягкие вероятности отсутствуют. В проверочной выборке есть новые темы и контрольные задачи тех же категорий (не полностью непересекающиеся навыки). Корпус является тестовым и слишком мал для универсального ассистента.

## Сравнение ядер

```powershell
& $python -u research/vcat/benchmark_sparse.py --device cpu --batches 8,16,32 --out benchmark03_cpu.json
& $python -u research/vcat/benchmark_sparse.py --device cuda --batches 8,16,32 --out benchmark03_gpu.json
```

Одинаковые начальные параметры, примеры, soft alpha, размер пакета для каждой пары. Проверяются CE и расхождения параметров. `Sparse` считает только выбранные строки групп и сохраняет локальные обновления. Это не fused CUDA, не offload и не разреженное хранение; `nonzero` и Python-циклы могут сделать его медленнее packed. Не использовать для основного обучения до замеров. При расхождении веса/CE benchmark завершится ошибкой. Переход к native CUDA после анализа этих результатов. Для Nano CPU рекомендован предварительно: прошлые замеры CPU и GPU различались мягкими целями; новый тест устраняет эту разницу.
