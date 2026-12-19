"""One shared feature contract for training and serving."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)
    gender: Literal["Female","Male"]
    SeniorCitizen: Literal[0,1]
    Partner: Literal["Yes","No"]
    Dependents: Literal["Yes","No"]
    tenure: int = Field(ge=0, le=120)
    PhoneService: Literal["Yes","No"]
    MultipleLines: Literal["Yes","No","No phone service"]
    InternetService: Literal["DSL","Fiber optic","No"]
    OnlineSecurity: Literal["Yes","No","No internet service"]
    OnlineBackup: Literal["Yes","No","No internet service"]
    DeviceProtection: Literal["Yes","No","No internet service"]
    TechSupport: Literal["Yes","No","No internet service"]
    StreamingTV: Literal["Yes","No","No internet service"]
    StreamingMovies: Literal["Yes","No","No internet service"]
    Contract: Literal["Month-to-month","One year","Two year"]
    PaperlessBilling: Literal["Yes","No"]
    PaymentMethod: Literal["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"]
    MonthlyCharges: float = Field(ge=0, le=10000)
    TotalCharges: float | None = Field(default=None, ge=0, le=1000000)

FEATURES = list(Customer.model_fields)
NUMERIC = ["tenure","MonthlyCharges","TotalCharges"]
CATEGORICAL = [c for c in FEATURES if c not in NUMERIC]
EXAMPLE = dict(gender="Female", SeniorCitizen=0, Partner="No", Dependents="No",
 tenure=3, PhoneService="Yes", MultipleLines="No", InternetService="Fiber optic",
 OnlineSecurity="No", OnlineBackup="No", DeviceProtection="No", TechSupport="No",
 StreamingTV="Yes", StreamingMovies="No", Contract="Month-to-month",
 PaperlessBilling="Yes", PaymentMethod="Electronic check", MonthlyCharges=85.0, TotalCharges=255.0)
