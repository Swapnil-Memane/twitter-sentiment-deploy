#Install Python image
FROM python:3.10-slim

# set working directory
WORKDIR /app

# copy requrements.txt for caching 
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt 

# copy project
COPY . .

# Expose Flask Default Port
EXPOSE 5000

# Run the application
CMD ["python", "app/flaskapp_lstm.py"]