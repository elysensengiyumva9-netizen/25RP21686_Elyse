from fastapi import FastAPI, Request, Depends, HTTPException, status, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from database import get_db, init_db, test_connection, User, Prediction
from auth import router as auth_router
from auth_utils import get_current_active_user
from pydantic import BaseModel
from typing import Optional
import joblib
import pandas as pd
import uvicorn
from datetime import datetime
import io

# Initialize FastAPI app
app = FastAPI(
    title="Loan Prediction System",
    description="ML-powered loan approval prediction with authentication",
    version="1.0.0"
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include authentication router
app.include_router(auth_router)

# Initialize database
@app.on_event("startup")
async def startup_event():
    """Initialize database on startup"""
    print(" Starting Loan Prediction System...")
    print(" Initializing database...")
   
    if test_connection():
        init_db()
        print(" Database initialized successfully!")
    else:
        print(" Database connection failed!")

# Load ML Model
print(" Loading ML model...")
try:
    model = joblib.load('model.pkl')
    scaler = joblib.load('scaler.pkl')
    label_encoders = joblib.load('label_encoders.pkl')
    feature_names = joblib.load('feature_names.pkl')
    print(" Model loaded successfully!")
except Exception as e:
    print(f" Error loading model: {e}")
    model = None

# Pydantic Models
class PredictionRequest(BaseModel):
    name: Optional[str] = None
    annual_income: float
    debt_to_income_ratio: float
    credit_score: int
    loan_amount: float
    interest_rate: float
    gender: str
    marital_status: str
    education_level: str
    employment_status: str
    loan_purpose: str
    grade_subgrade: str

class PredictionResponse(BaseModel):
    prediction: str
    prediction_value: int
    approval_probability: float
    rejection_probability: float

# Serve static files (HTML, CSS, JS)
@app.get("/", response_class=HTMLResponse)
async def read_root():
    """Redirect to login page"""
    return FileResponse('login.html')

@app.get("/login.html", response_class=HTMLResponse)
async def login_page():
    return FileResponse('login.html')

@app.get("/forgot-password.html", response_class=HTMLResponse)
async def forgot_password_page():
    return FileResponse('forgot-password.html')

@app.get("/reset-password.html", response_class=HTMLResponse)
async def reset_password_page():
    return FileResponse('reset-password.html')

@app.get("/index.html", response_class=HTMLResponse)
async def index_page():
    return FileResponse('index.html')

# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "database_connected": test_connection()
    }

# Prediction endpoint (protected)
@app.post("/predict", response_model=PredictionResponse)
async def predict(
    request: PredictionRequest,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db)
):
    """Make loan prediction (requires authentication)"""
   
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ML model not loaded"
        )
   
    try:
        # Create DataFrame
        test_data = pd.DataFrame({
            'annual_income': [request.annual_income],
            'debt_to_income_ratio': [request.debt_to_income_ratio],
            'credit_score': [request.credit_score],
            'loan_amount': [request.loan_amount],
            'interest_rate': [request.interest_rate],
            'gender': [request.gender],
            'marital_status': [request.marital_status],
            'education_level': [request.education_level],
            'employment_status': [request.employment_status],
            'loan_purpose': [request.loan_purpose],
            'grade_subgrade': [request.grade_subgrade]
        })
       
        # Encode categorical features
        categorical_features = ['gender', 'marital_status', 'education_level',
                               'employment_status', 'loan_purpose', 'grade_subgrade']
       
        for col in categorical_features:
            if col in label_encoders:
                le = label_encoders[col]
                try:
                    test_data[col] = le.transform(test_data[col])
                except ValueError:
                    test_data[col] = 0
       
        # Ensure column order
        test_data = test_data[feature_names]
       
        # Scale features
        test_data_scaled = scaler.transform(test_data)
       
        # Make prediction
        prediction = model.predict(test_data_scaled)[0]
        prediction_proba = model.predict_proba(test_data_scaled)[0]
       
        # Save prediction to database
        db_prediction = Prediction(
            name=request.name,
            annual_income=request.annual_income,
            debt_to_income_ratio=request.debt_to_income_ratio,
            credit_score=request.credit_score,
            loan_amount=request.loan_amount,
            interest_rate=request.interest_rate,
            gender=request.gender,
            marital_status=request.marital_status,
            education_level=request.education_level,
            employment_status=request.employment_status,
            loan_purpose=request.loan_purpose,
            grade_subgrade=request.grade_subgrade,
            prediction=int(prediction),
            probability=float(prediction_proba[1]),
            user_id=current_user.id
        )
        db.add(db_prediction)
        db.commit()
       
        result = {
            'prediction': 'APPROVED' if prediction == 1 else 'REJECTED',
            'prediction_value': int(prediction),
            'approval_probability': float(prediction_proba[1]),
            'rejection_probability': float(prediction_proba[0])
        }
       
        print(f" Prediction made for user {current_user.username}: {result['prediction']}")
        return result
       
    except Exception as e:
        print(f" Prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction error: {str(e)}"
        )

# Get user's prediction history
@app.get("/predictions/history")
async def get_prediction_history(
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db)
):
    """Get user's prediction history"""
    predictions = db.query(Prediction).filter(
        Prediction.user_id == current_user.id
    ).order_by(Prediction.created_at.desc()).limit(50).all()
   
    return {
        "total": len(predictions),
        "predictions": [
            {
                "id": p.id,
                "name": p.name,
                "prediction": "APPROVED" if p.prediction == 1 else "REJECTED",
                "approval_probability": p.probability,
                "rejection_probability": 1 - p.probability,
                "loan_amount": p.loan_amount,
                "annual_income": p.annual_income,
                "credit_score": p.credit_score,
                "created_at": p.created_at.isoformat()
            }
            for p in predictions
        ]
    }

# Batch prediction endpoint (protected)
@app.post("/batch_predict")
async def batch_predict(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db)
):
    """Handle batch predictions from CSV and save to database (requires authentication)"""
   
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ML model not loaded"
        )
   
    try:
        # Read CSV
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        print(f" Processing {len(df)} applicants from CSV")
        print(f" CSV Columns: {df.columns.tolist()}")
       
        predictions = []
        saved_count = 0
       
        for idx, row in df.iterrows():
            try:
                # Create prediction DataFrame
                test_data = pd.DataFrame({
                    'annual_income': [float(row['annual_income'])],
                    'debt_to_income_ratio': [float(row['debt_to_income_ratio'])],
                    'credit_score': [int(row['credit_score'])],
                    'loan_amount': [float(row['loan_amount'])],
                    'interest_rate': [float(row['interest_rate'])],
                    'gender': [str(row['gender'])],
                    'marital_status': [str(row['marital_status'])],
                    'education_level': [str(row['education_level'])],
                    'employment_status': [str(row['employment_status'])],
                    'loan_purpose': [str(row['loan_purpose'])],
                    'grade_subgrade': [str(row['grade_subgrade'])]
                })
               
                # Encode categorical features
                for col in ['gender', 'marital_status', 'education_level',
                           'employment_status', 'loan_purpose', 'grade_subgrade']:
                    if col in label_encoders:
                        try:
                            test_data[col] = label_encoders[col].transform(test_data[col])
                        except:
                            test_data[col] = 0
               
                # Ensure correct column order
                test_data = test_data[feature_names]
               
                # Scale features
                test_data_scaled = scaler.transform(test_data)
               
                # Make prediction
                prediction = model.predict(test_data_scaled)[0]
                prediction_proba = model.predict_proba(test_data_scaled)[0]
               
                # Get name from CSV or generate one
                applicant_name = row.get('name', f"Batch Applicant {idx + 1}")
                if pd.isna(applicant_name) or applicant_name == '':
                    applicant_name = f"Batch Applicant {idx + 1}"
               
                # Save each prediction to database
                db_prediction = Prediction(
                    name=str(applicant_name),
                    annual_income=float(row['annual_income']),
                    debt_to_income_ratio=float(row['debt_to_income_ratio']),
                    credit_score=int(row['credit_score']),
                    loan_amount=float(row['loan_amount']),
                    interest_rate=float(row['interest_rate']),
                    gender=str(row['gender']),
                    marital_status=str(row['marital_status']),
                    education_level=str(row['education_level']),
                    employment_status=str(row['employment_status']),
                    loan_purpose=str(row['loan_purpose']),
                    grade_subgrade=str(row['grade_subgrade']),
                    prediction=int(prediction),
                    probability=float(prediction_proba[1]),
                    user_id=current_user.id
                )
                db.add(db_prediction)
                saved_count += 1
               
                # Include all fields in the response for display
                predictions.append({
                    'row': idx + 1,
                    'name': applicant_name,
                    'prediction': 'APPROVED' if prediction == 1 else 'REJECTED',
                    'approval_probability': float(prediction_proba[1]),
                    'rejection_probability': float(prediction_proba[0]),
                    'loan_amount': float(row['loan_amount']),
                    'annual_income': float(row['annual_income']),
                    'credit_score': int(row['credit_score'])
                })
               
                print(f" Row {idx + 1} ({applicant_name}): {predictions[-1]['prediction']}")
               
            except Exception as row_error:
                print(f" Error processing row {idx + 1}: {row_error}")
                predictions.append({
                    'row': idx + 1,
                    'error': str(row_error),
                    'prediction': 'ERROR',
                    'approval_probability': 0.0,
                    'rejection_probability': 0.0
                })
       
        # Commit all predictions to database
        try:
            db.commit()
            print(f" Successfully saved {saved_count} predictions to database")
        except Exception as commit_error:
            db.rollback()
            print(f" Error committing to database: {commit_error}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Database commit error: {str(commit_error)}"
            )
       
        # Calculate summary statistics
        approved = sum(1 for p in predictions if p.get('prediction') == 'APPROVED')
        rejected = sum(1 for p in predictions if p.get('prediction') == 'REJECTED')
        errors = sum(1 for p in predictions if p.get('prediction') == 'ERROR')
       
        print(f" Batch prediction complete: {approved} approved, {rejected} rejected, {errors} errors")
       
        summary = {
            'total': len(predictions),
            'approved': approved,
            'rejected': rejected,
            'errors': errors,
            'saved_to_database': saved_count,
            'approval_rate': (approved / (approved + rejected) * 100) if (approved + rejected) > 0 else 0
        }
       
        print(f" Summary being returned: {summary}")
       
        return {
            'predictions': predictions,
            'summary': summary
        }
       
    except pd.errors.EmptyDataError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="CSV file is empty"
        )
    except KeyError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Missing required column in CSV: {str(e)}"
        )
    except Exception as e:
        db.rollback()
        print(f" Batch prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Batch prediction error: {str(e)}"
        )

if __name__ == "__main__":
    print("\n" + "="*70)
    print(" Loan Prediction System with Authentication Starting...")
    print("="*70)
    print("📍 API Server: http://127.0.0.1:8000")
    print("📍 API Docs: http://127.0.0.1:8000/docs")
    print("📍 Login Page: http://127.0.0.1:8000/login.html")
    print("="*70)
    print(" Authentication Endpoints:")
    print("   POST /auth/register - Register new user")
    print("   POST /auth/login - Login user")
    print("   POST /auth/forgot-password - Request password reset")
    print("   POST /auth/reset-password - Reset password")
    print("   GET  /auth/me - Get current user")
    print("="*70)
    print(" Prediction Endpoints (Protected):")
    print("   POST /predict - Single prediction")
    print("   POST /batch_predict - Batch predictions")
    print("   GET  /predictions/history - Get prediction history")
    print("="*70 + "\n")
   
    uvicorn.run(app, host="127.0.0.1", port=8000)