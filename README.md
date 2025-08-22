# AI-Powered Credit Risk Assessment System

This is a machine learning-based credit risk assessment system that helps financial institutions make data-driven lending decisions. The system predicts the probability of loan default and suggests appropriate interest rates based on the applicant's risk profile.

## Features

- **Risk Prediction**: Predicts the probability of loan default using machine learning
- **Interest Rate Calculation**: Dynamically calculates interest rates between 7% and 18% based on risk
- **Explainable AI**: Provides insights into the factors influencing the decision
- **User-friendly Interface**: Intuitive web interface for loan officers
- **REST API**: Fully documented API for integration with other systems

## Prerequisites

- Python 3.8+
- pip (Python package manager)
- Virtual environment (recommended)

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd credit-risk-assessment
   ```

2. Create and activate a virtual environment:
   ```bash
   # On Windows
   python -m venv venv
   .\venv\Scripts\activate
   
   # On macOS/Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

## Data Preparation

1. Create a `data` directory in the project root
2. Place your loan dataset (CSV format) in the `data` directory
3. Ensure the dataset contains the required columns (refer to the data dictionary below)

## Training the Model

To train a new model:

```bash
python train_model.py
```

This will:
1. Load and preprocess the data
2. Train an XGBoost classifier
3. Save the model and preprocessor to the `models` directory

## Running the Application

The application consists of two main components:

### 1. Backend API (FastAPI)

Start the FastAPI server:

```bash
uvicorn app.main:app --reload
```

The API will be available at `http://localhost:8000`

### 2. Frontend (Streamlit)

In a separate terminal, start the Streamlit app:

```bash
streamlit run streamlit_app.py
```

The web interface will open in your default browser at `http://localhost:8501`

## API Documentation

Once the FastAPI server is running, you can access the interactive API documentation at:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

### Endpoints

- `POST /predict`: Submit a loan application and get a risk assessment
- `GET /`: Health check endpoint

## Data Dictionary

The model uses the following features:

| Feature | Type | Description |
|---------|------|-------------|
| annual_inc | float | Annual income of the applicant |
| dti | float | Debt-to-income ratio |
| fico_range_low | int | Lower bound of FICO score range |
| fico_range_high | int | Upper bound of FICO score range |
| loan_amnt | float | Loan amount requested |
| term | string | Loan term (36 or 60 months) |
| int_rate | float | Interest rate on the loan |
| purpose | string | Purpose of the loan |
| home_ownership | string | Home ownership status |
| revol_util | float | Revolving line utilization rate |
| pub_rec | int | Number of derogatory public records |
| pub_rec_bankruptcies | int | Number of public record bankruptcies |
| open_acc | int | Number of open credit lines |
| total_acc | int | Total number of credit lines |
| credit_length_years | float | Length of credit history in years |

## Model Performance

The model's performance is evaluated using the following metrics:
- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Built with FastAPI and Streamlit
- Uses XGBoost for machine learning
- Inspired by real-world credit risk assessment systems
