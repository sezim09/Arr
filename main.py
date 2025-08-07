from fastapi import FastAPI
import joblib
import uvicorn
from pydantic import BaseModel

work_app = FastAPI()

scaler = joblib.load('scaler (18).pkl.')
model = joblib.load('model_rf.pkl')

job = ['Healthcare Representative', 'Human Resources', 'Laboratory Technician', 'Manager', 'Manufacturing Director', 'Research Director', 'Research Scientist', 'Sales Executive', 'Sales Representative']
overtime = ['No', 'Yes']


class EmploySchema(BaseModel):
    MonthlyIncome: int
    DistanceFromHome: int
    JobSatisfaction: int
    Age: int
    EnvironmentSatisfaction: int
    YearsAtCompany: int
    WorkLifeBalance: int
    JobRole: str
    OverTime: str




@work_app.post('/predict/')
async def predict(person: EmploySchema):
    person_dict = person.dict()
    job_new = person_dict.pop('JobRole')
    job_1_0 = [1 if job_new == i else 0 for i in job]

    overtime_new = person_dict.pop('OverTime')
    overtime1_0 = [1 if overtime_new == i else 0 for i in overtime]


    features = list(person_dict.values()) + overtime1_0 + job_1_0

    scaled_data = scaler.transform([features])
    pred = model.predict(scaled_data)[0]

    return {"prediction": "Yes" if pred == 1 else "No"}


if __name__ == '__main__':
    uvicorn.run(work_app, host='127.0.0.1', port=8050)