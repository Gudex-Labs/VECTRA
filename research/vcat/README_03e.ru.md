# VCAT 0.3e — Recurrent Credit Assignment Preview

Патч поверх 0.3d. Не заменяет нативные ядра, исходный SDK или старые модели.

## Формулы

Для каждой независимой координаты h' = a h + (1-a) g x, где x — фиксированное случайное представление текущего байтового токена, a — обучаемый коэффициент затухания, g — обучаемый входной коэффициент. Следы производных e_a' = a e_a + h - g x; e_g' = a e_g + (1-a)x. Они вычисляются только вперёд. Параметры заморожены внутри мини-пакета. Ошибка softmax дополнительного выхода передаётся через транспонированные веса **только этого модуля**, умножается на следы, накапливается до конца пакета. Для замороженного представления вопроса суммируются сигналы всех байтов ответа. Две независимые траектории состояния (вопрос, уже выданные байты ответа) разделяют коэффициенты a/g, имеют отдельные выходные матрицы. Никакого глобального BPTT, autograd, attention, поиска готовых ответов. Это точный локальный forward-mode для диагонального рекуррентного модуля, не новый алгоритм обучения всего исходного VECTRA.

128 координат: 67 076 обучаемых FP32 параметров плюс фиксированная таблица 33 280 FP32 элементов. Состояния и следы O(B*d); кэш замороженных логитов ограничен 128 МиБ на вызов, не предназначен для большого корпуса. Обучение и инференс надстройки пока CPU NumPy; оригинальное ядро читается в CPU NumPy. Сохраняются только веса надстройки и SHA256 базового .vectra. Не совместимы с PCM .npz. При инференсе оба файла обязательны. Формат исходных чекпоинтов неизменен.

## Данные и проверка

order_probe_v01.jsonl: 96 train, 24 val, 24 test, разные шаблоны формулировок; комбинации букв повторяются между разделами. Ответ — первый символ пары. Для перевёрнутой пары сохраняется тот же набор символов, но меняется ответ. Это проверка порядка, а не доказательство семантики. Тестовая часть не используется для выбора чекпоинта. Случайный выбор из 4 букв — 25%. Контроль `--credit-lr 0` оставляет a/g фиксированными, но обучает выход. `fixture03e.json` — фактический локальный эксперимент с нулевыми базовыми логитами, не SDK и не модель пользователя. Оба режима дали 100% на 24 test; CE 0.092419 против 0.300846; оба дали 100% exact sequence на оригинальной и переставленной паре. В реальном SDK результаты могут отличаться.

## Windows

Из корня VECTRA-local, с уже настроенными путями DLL:

```powershell
$python = '.\.venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:VCAT_ENGINE = 'packed'
Remove-Item Env:VCAT_RUNTIME_BATCH -ErrorAction SilentlyContinue
& $python -u -m unittest discover -s research/vcat -p 'test*.py' -v
$probeBest = (Get-Content vcat_runs/context_probe_v01/best_checkpoint.json -Raw | ConvertFrom-Json).checkpoint
$probeBase = "vcat_runs/context_probe_v01/$probeBest"
& $python -u research/vcat/recurrent_credit.py train --checkpoint $probeBase --data vcat_data/order_probe_v01.jsonl --epochs 60 --batch 8 --lr 2 --credit-lr 0.1 --out vcat_runs/order03e
& $python -u research/vcat/recurrent_credit.py evaluate --checkpoint $probeBase --memory vcat_runs/order03e/best.recurrent.npz --data vcat_data/order_probe_v01.jsonl --split test --out order03e.json
& $python -u research/vcat/recurrent_credit.py train --checkpoint $probeBase --data vcat_data/order_probe_v01.jsonl --epochs 60 --batch 8 --lr 2 --credit-lr 0 --out vcat_runs/order03e_fixed
& $python -u research/vcat/recurrent_credit.py evaluate --checkpoint $probeBase --memory vcat_runs/order03e_fixed/best.recurrent.npz --data vcat_data/order_probe_v01.jsonl --split test --out order03e_fixed.json
$ruBest = (Get-Content vcat_runs/chatgpt_ru_v03_native/best_checkpoint.json -Raw | ConvertFrom-Json).checkpoint
$ruBase = "vcat_runs/chatgpt_ru_v03_native/$ruBest"
& $python -u research/vcat/recurrent_credit.py train --checkpoint $ruBase --data vcat_data/teacher_ru_v03.jsonl --epochs 12 --batch 8 --lr 0.3 --credit-lr 0.05 --out vcat_runs/ru03e
& $python -u research/vcat/recurrent_credit.py evaluate --checkpoint $ruBase --memory vcat_runs/ru03e/best.recurrent.npz --data vcat_data/teacher_ru_v03.jsonl --split val --out ru03e.json
& $python -u research/vcat/recurrent_credit.py chat --checkpoint $ruBase --memory vcat_runs/ru03e/best.recurrent.npz --prompt 'Что такое Луна?'
```

Сравниваем правильные, чужие и пустые вопросы; оценивать смысл по свободной генерации отдельно. Для русского корпуса используется старая val, а не независимый test. Новые папки запуска обязательны при повторе. `test_fast.py` изолирует выбор Packed в parity-тесте от VCAT_ENGINE. 7 локальных PASS + 1 SDK SKIP; полная проверка Windows — 53 теста при установленных предыдущих патчах и DLL. Нативные CUDA и CPU здесь повторно не тестировались. Не утверждать, что языковая проблема решена или 0.3e быстрее базового ядра.
