# Career Guidance System

A machine learning-powered web application that provides personalized career recommendations based on user responses to a comprehensive questionnaire. Built with FastAPI and scikit-learn.

## Features

- **Interactive Questionnaire**: Comprehensive assessment covering various aspects of personality, work preferences, and technical interests
- **ML-Powered Predictions**: Uses RandomForest classifier to predict top 3 career recommendations
- **Detailed Career Information**: Provides career descriptions, recommended courses, and resource categories for each recommendation
- **Modern Web Interface**: Clean and user-friendly HTML interface built with Jinja2 templates
- **RESTful API**: FastAPI backend with proper error handling and validation

## Technologies Used

- **Backend Framework**: FastAPI
- **Machine Learning**: scikit-learn (RandomForestClassifier)
- **Data Processing**: pandas, numpy
- **Template Engine**: Jinja2
- **Model Persistence**: joblib
- **Server**: uvicorn

## Project Structure

```
Career_Guide/
├── app.py                      # Main FastAPI application
├── model_training.py           # Model training script
├── prediction_test.py          # Prediction testing script
├── requirements.txt            # Python dependencies
├── career_guidance_dataset.csv # Training dataset
├── models/                     # Trained model files
│   ├── career_guidance_model.joblib
│   └── encoder_metadata.json
└── templates/                  # HTML templates
    ├── homepage.html
    └── check_test.html
```

## Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd Career_Guide
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Train the model** (if not already trained)
   ```bash
   python model_training.py
   ```
   This will generate the model files in the `models/` directory.

## Usage

### Running the Application

Start the FastAPI server:

```bash
python app.py
```

Or using uvicorn directly:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

The application will be available at `http://localhost:8000`

### API Endpoints

- **GET `/`**: Homepage with the career guidance questionnaire
- **GET `/test`**: Test page for checking predictions
- **POST `/predict`**: Submit questionnaire responses and receive career recommendations

### Example API Request

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/x-www-form-urlencoded" \
  -d "q1=analytical&q2=leader&..."
```

### Response Format

```json
{
  "careers": [
    {
      "career": "Software Engineer",
      "confidence": "85.23%",
      "description": "Career description...",
      "courses": ["Course 1", "Course 2"],
      "resources": ["Resource Category 1", "Resource Category 2"]
    }
  ]
}
```

## Model Training

The model can be retrained using the `model_training.py` script:

```bash
python model_training.py
```

This script:
- Loads the dataset from `career_guidance_dataset.csv`
- Preprocesses categorical, numerical, and multi-select features
- Trains a RandomForest classifier
- Saves the model and encoder metadata to the `models/` directory
- Displays training and test accuracy metrics

## Development

### Testing Predictions

Use the `prediction_test.py` script to test predictions programmatically:

```bash
python prediction_test.py
```

## Requirements

See `requirements.txt` for the complete list of dependencies. Key packages include:

- fastapi==0.104.1
- uvicorn==0.24.0
- scikit-learn==1.3.2
- pandas==2.1.3
- numpy==1.26.2
- joblib==1.3.2
- jinja2==3.1.2

## License

[Add your license here]

## Contributing

[Add contribution guidelines here]

## Contact

[Add contact information here]

