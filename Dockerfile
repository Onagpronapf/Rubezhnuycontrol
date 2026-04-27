# Используем легковесный образ Python
FROM python:3.9-slim

# Устанавливаем рабочую директорию внутри контейнера
WORKDIR /app

# Копируем список библиотек
COPY requirements.txt .

# Устанавливаем зависимости
RUN pip install --no-cache-dir -r requirements.txt

# Копируем скрипт и датасет в контейнер
COPY Rubezhka.py .
COPY XAU_1d_data.csv .

# Команда для запуска при старте контейнера
CMD ["python", "Rubezhka.py"]