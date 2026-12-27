# Как проверяли открытые прототипы

## 1. Готовый пример MediaPipe

Скрипт [sample_audio_classification.py](https://github.com/Kazuhito00/mediapipe-python-sample/blob/fe486f4cdd3bf5c0e5ef7448277f8a53aedd9cea/sample_audio_classification.py) из проекта Kazuhito00 запущен без правок на пяти WAV. Вместо автоматической загрузки latest заранее подложен файл модели из проекта. Все пять запусков завершились успешно. Сохранён [вывод программы](../reports/reference.txt).

В первом примере бензопилы модель вывела Chainsaw в третьем фрагменте. Во втором примере первым по оценке во всех пяти фрагментах оказался Vehicle. Для дождя лидировали Rain и Water. Для вертолёта во всех пяти фрагментах лидировал Helicopter. В записи лая один раз лидировал класс домашних животных, четыре раза — тишина.

Чтобы повторить проверку в Linux, из корня EcoWatch выполните команды в активированном окружении. Для новой копии внешнего проекта нужен свободный путь `../mediapipe-python-sample`.

```bash
python -m pip install -r requirements-reference.txt
git clone https://github.com/Kazuhito00/mediapipe-python-sample.git ../mediapipe-python-sample
git -C ../mediapipe-python-sample checkout fe486f4cdd3bf5c0e5ef7448277f8a53aedd9cea
ROOT="$PWD"
(
  cd ../mediapipe-python-sample
  mkdir -p model
  cp "$ROOT/data/yamnet.tflite" model/yamnet_float32.tflite
  for wav in "$ROOT"/data/demo/*.wav
  do
    python sample_audio_classification.py --input_audio "$wav"
  done
)
```

## 2. Прямой вызов YAMNet и сверка

Проверили две реализации классификации звука по [примеру MediaPipe Audio Classifier](https://ai.google.dev/edge/mediapipe/solutions/audio/audio_classifier/python) и [примеру классификации TensorFlow Lite](https://github.com/tensorflow/examples/tree/master/lite/examples/audio_classification/raspberry_pi). Для второго подхода использовали интерпретатор LiteRT с WAV вместо микрофона. Оборудование Raspberry Pi не тестировалось.

[Проверочный скрипт](../scripts/check_prototypes.py) подаёт одни и те же 50 окон в MediaPipe AudioClassifier и LiteRT Interpreter. Он сравнивает оценку именно Chainsaw, даже когда другой класс занял первое место. В обоих случаях использованы одни веса. Это проверка реализации ввода и вывода, а не сопоставление качества разных моделей.

```bash
python -m pip install -r requirements-reference.txt
python -m scripts.check_prototypes
```

Среда проверки — Python 3.12, Linux x86-64, MediaPipe 1.5.0, ai-edge-litert 2.5.0. На всех 50 окнах максимальная абсолютная разница равна 0. Полный [протокол сравнения](../reports/prototypes.csv) содержит имя, номер окна с нуля и обе оценки. Внешний пример из первого раздела сам нарезает запись. Его отметки времени нельзя напрямую сравнивать с окнами по 0,975 с с шагом 0,48 с.

## Что добавлено в EcoWatch

Для основной программы выбран LiteRT. Он позволяет задавать перекрытие окон, обрабатывать очередь WAV и извлекать оценку нужного класса напрямую. В проекте добавлены объединение событий, отчёт с воспроизведением, журнал сигналов, подбор порога и проверка ошибок на независимой от подбора части ESC-50.
