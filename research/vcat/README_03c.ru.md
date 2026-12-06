# VECTRA VCAT 0.3c — Native CUDA Preview

Патч поверх установленного VCAT 0.3b (и 0.3a). Заменяет только `research/vcat/fast.py`, добавляет `cuda_engine.py`, исходники `native_cuda`, тесты, benchmark и отдельный синтетический диагностический корпус. Предыдущие датасеты, checkpoint и CPU DLL сохраняются. Исходный SDK не изменяется.

## Результаты и границы

- В присланном логе 0.3b: 27/27 тестов подтверждено пользователем, 4 132 B/s (первая эпоха), 39 секунд за четыре эпохи, лучшая CE 1.65405 (эпоха 4).
- Диагностика вопроса: правильный 1.659427, неправильный 1.659431, пустой 1.657163 nats/byte; ответы одинаковы. Контекстное качество НЕ пройдено.
- 0.3c: написаны исходники CUDA, Python-обвязка и тесты. На локальном CPU проверена Python-интеграция и регрессии (37 тестов: 26 PASS, 11 SKIP, 0 FAIL; см. TESTS_03c_LOCAL.txt). CUDA Toolkit / GPU и оригинальный SDK отсутствуют в тестовой среде; CUDA НЕ компилировалась и НЕ запускалась. Скорость неизвестна.

## Ядро

CMake, CUDA C++17, FP32, compute capability 6.1 (GTX 1050 Ti). Блок на строку маршрутизации, блок на группу/строку для рекуррентного шага, отдельное детерминированное накопление первого слоя и обновление параметров по активным строкам. Используются те же формулы Code SGD, что и в Packed/AVX2. Выходная голова и обновление embedding остаются на Torch. Нет глобального backpropagation, нет Transformer. Прототип поддерживает только фиксированную топологию, байтовый словарь 260, FP32, binary Code SGD, один шаг рассуждения, без APMU и usage balance. Динамическая топология, квантование, большой масштаб и CUDA Graphs не реализованы. Workspace ограничен 256 группами, 512 строками batch, 512 размерностью группы, 8 входными рёбрами и дополнительным ограничением индексации; не означает, что все максимумы одновременно помещаются в 4 ГБ. Запуски выполняются на одном CUDA stream, который использован при создании engine. Проверки конечности выполняются перед экспортом, предыдущий checkpoint сохраняется при ошибке. Путь не транзакционный внутри эпохи: при сбое нужно перезапустить её из последнего checkpoint.

## Windows

Установить CUDA Toolkit 12.9.x или другой совместимый с Pascal Toolkit 11.8–12.9 и MSVC toolset, поддерживаемый именно этим Toolkit. CUDA 13 не компилирует sm_61. Версия CUDA в `nvidia-smi` — возможность драйвера, не версия `nvcc`. Архив: https://developer.nvidia.com/cuda-toolkit-archive. PyTorch cu118 можно оставить. Если Toolkit уже есть, не переустанавливать его без необходимости.

```powershell
cd D:\Gudex\AI\VECTRA-local
$python = '.\.venv\Scripts\python.exe'
nvcc --version
# Пример для установленной CUDA 12.9. При другой версии заменить 12.9.
cmake -S research/vcat/native_cuda -B build/vcat-native-cuda -G 'Visual Studio 17 2022' -A x64 -T 'cuda=12.9' -DCMAKE_CUDA_ARCHITECTURES=61
cmake --build build/vcat-native-cuda --config Release
$env:VCAT_CUDA_LIB = (Get-ChildItem build/vcat-native-cuda -Recurse -Filter vcat_native_cuda.dll | Select-Object -First 1).FullName
if (-not $env:VCAT_CUDA_LIB -or -not (Test-Path $env:VCAT_CUDA_LIB)) { throw 'CUDA DLL not found' }
# Указать прежнюю AVX2 DLL для регрессии CPU.
$env:VCAT_NATIVE_LIB = (Get-ChildItem build/vcat-native-avx2 -Recurse -Filter vcat_native_cpu.dll | Select-Object -First 1).FullName
$env:VCAT_ENGINE = 'packed'
Remove-Item Env:VCAT_RUNTIME_BATCH -ErrorAction SilentlyContinue
& $python -m unittest discover -s research/vcat -p 'test*.py' -v
# Ожидание: 37/37 (не SKIP). При ошибке остановиться, сохранить лог.
& $python -u research/vcat/benchmark_cuda.py --batches 8,16,32 --repeats 3 --out benchmark03c_gpu.json
```

Benchmark сравнивает Packed CUDA и Native CUDA с одинаковыми весами, данными, batch, alpha и числом шагов. Паритет проверяется в каждом повторе. Измеряется медиана скорости, peak allocated VRAM (Torch; не общая VRAM всей ОС). Для soft distillation отдельно применить `--data vcat_data/teacher.jsonl --alpha 0.5 --out benchmark03c_soft.json`.

Если проверка CUDA пройдена:

```powershell
$env:VCAT_ENGINE = 'native_cuda'
$env:VCAT_CPU_THREADS = '4'
& $python -u research/vcat/monitor.py train --data vcat_data/teacher_ru_v03.jsonl --device cuda --profile nano --batch 16 --epochs 4 --alpha 0 --out vcat_runs/chatgpt_ru_v03_cuda
```

Тот же dataset/seed/batch, что у CPU 0.3b. Использовать новую папку результатов. Даже если GPU медленнее AVX2, сохраняем CPU как штатный runtime. Не требовать искусственного ускорения; отчёт включает реальные замеры.

## Контекстный эксперимент (независимый)

`context_probe_v01.jsonl`: искусственная задача произвольного соответствия восьми кодов восьми цифрам, 96 train / 32 val; validation содержит другие шаблоны вопросов, те же значения кодов. Это не корпус общих знаний и не проверка полноценного понимания языка. Новые данные не смешивать с v03.

```powershell
$env:VCAT_ENGINE = 'native'
& $python -u research/vcat/monitor.py train --data vcat_data/context_probe_v01.jsonl --device cpu --profile nano --batch 8 --epochs 20 --alpha 0 --out vcat_runs/context_probe_v01
$best = (Get-Content vcat_runs/context_probe_v01/best_checkpoint.json -Raw | ConvertFrom-Json).checkpoint
& $python -u research/vcat/context_probe.py --checkpoint "vcat_runs/context_probe_v01/$best" --out context_probe03c.json
```

При желании оценить последний checkpoint тоже; best выбирается по CE первого байта + EOS, а не по restricted accuracy. Отчёт оценивает CE первого байта, точность по полному словарю и среди 8 цифр (chance=12.5%), изменение предсказаний при контрфактуальном вопросе. Положительный gap и точность выше случайной — только начальные признаки зависимости от вопроса. Если gap около нуля, необходим отдельный Context Learning stage (не скрывать результат увеличением модели или числа эпох). Сохраняем исходный код/данные/seed для повторения.

Следующие этапы: 0.3d Context Learning (контролируемые эксперименты с долговременным состоянием и локальным credit assignment), затем mixed precision / low-memory / quantization / offload. Масштабирование не считается подтверждённым до успешного контекстного теста.
