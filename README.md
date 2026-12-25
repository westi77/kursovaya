# Сегментация текстур на спутниковых снимках

Курсовая работа: сравнение K-Means и Mean Shift для попиксельной сегментации аэрофотоснимков.
Код на C++17, используется OpenCV (core, imgproc, imgcodecs).


## Что делает

Программа читает датасет Semantic Segmentation of Aerial Imagery из `data/raw`,
считает для каждого пикселя цвет Lab, локально усреднённый цвет, восемь энергий Габора
и локальное стандартное отклонение, а потом сравнивает 4 метода:

- `kmeans_color` — K-Means только по цвету;
- `kmeans_texture` — K-Means по цвету и текстуре;
- `meanshift_color` — Mean Shift + K-Means по цвету;
- `meanshift_texture` — Mean Shift + K-Means по цвету и текстуре.

Тайлы 1–5 идут на обучение, тайл 6 на валидацию, тайлы 7–8 на тест.
Сид фиксирован: `67`.

## Сборка

Нужны CMake, компилятор C++17 и OpenCV 4 (проверял на Ubuntu 24.04, GCC 13, OpenCV 4.6):

```bash
sudo apt install build-essential cmake libopencv-dev
```

Сборка из корня проекта:

```bash
cmake -S . -B build
cmake --build build -j
```

## Запуск

```bash
./build/texture_segmentation "data/raw" results --tune
```

`--tune` включает подбор `sp` и `sr` для Mean Shift по валидации. Без него
используются значения по умолчанию (`sp=10`, `sr=40`). Остальные параметры
(`K=5`, окно сглаживания 5, веса 1.5 и 0.7) заданы константами в начале `src/main.cpp`.

Метрики и матрицы ошибок сохраняются в `results/metrics/`, цветные карты — в `results/predictions/`,
карты признаков — в `results/features/`.

## Отчёт

Готовый PDF отчёта лежит в `docs/report/report.pdf`.

## Датасет

Semantic Segmentation of Aerial Imagery (72 снимка, 5 классов + `unlabeled`, лицензия CC BY 4.0):
<https://www.kaggle.com/datasets/humansintheloop/semantic-segmentation-of-aerial-imagery>

После распаковки должно быть `data/raw/Semantic segmentation dataset/Tile 1 ... Tile 8`.

## Структура

```
src/
  common.h/.cpp           загрузка снимков и масок, палитра
  texture_features.h/.cpp признаки пикселя
  segmentation.h/.cpp     K-Means, Mean Shift, сглаживание, силуэт
  metrics.h/.cpp          матрица ошибок, сопоставление кластеров, PA/IoU/F1/kappa
  main.cpp                сценарий эксперимента и сохранение результатов
docs/report/              report.pdf
results/                  результаты последнего запуска
data/raw/                 датасет
CMakeLists.txt
```
