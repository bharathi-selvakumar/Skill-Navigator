# app.py
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
import pandas as pd
import joblib, json, traceback
from contextlib import asynccontextmanager
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Paths
MODEL_PATH = "models/career_guidance_model.joblib"
ENCODER_META_PATH = "models/encoder_metadata.json"

# Globals
model = None
encoders = None

# Value mappings for form fields
q1_map = {
    'analytical': 'Break it down systematically into smaller components',
    'creative': 'Look for creative, unconventional solutions',
    'collaborative': 'Discuss with others to gain different perspectives',
    'research': 'Research existing solutions before attempting my own'
}

q2_map = {
    'leader': 'Team leader who coordinates everyone\'s efforts',
    'innovator': 'Idea generator who proposes new approaches',
    'analyst': 'Data analyst who processes information and finds patterns',
    'implementer': 'Practical implementer who executes the plans',
    'critic': 'Critical evaluator who identifies potential issues'
}

q4_map = {
    'fast': 'High-intensity multitasking across several concurrent projects',
    'steady': 'Methodical focus on completing one task thoroughly before moving to the next',
    'varied': 'Adaptive pacing with alternating periods of intense work and reflective planning',
    'deadline': 'Deadline-oriented with heightened productivity as time constraints approach'
}

q5_map = {
    'analysis': 'Conduct a thorough root cause analysis to develop a comprehensive solution',
    'unconventional': 'Explore unconventional approaches that might circumvent the obstacle',
    'collaboration': 'Consult with mentors, colleagues, or experts for guidance and alternate perspectives',
    'perspective': 'Step back to gain perspective before developing a revised approach',
    'learning': 'Integrated learning combining multiple approaches'
}

q6_map = {
    'visual': 'Visual representations (diagrams, infographics, video demonstrations)',
    'reading': 'Comprehensive reading of authoritative texts and written resources',
    'auditory': 'Interactive discussions, lectures, and verbal explanations',
    'kinesthetic': 'Practical application and hands-on experimentation',
    'mixed': 'Integrated learning combining multiple approaches'
}

q8_map = {
    'deductive': 'I prefer using established rules and principles to reach conclusions (deductive reasoning)',
    'inductive': 'I look for patterns in specific examples to form general principles (inductive reasoning)',
    'abductive': 'I generate the most likely explanation based on limited information (abductive reasoning)',
    'systems': 'I consider how all components interact within the whole system (systems thinking)'
}

q9_map = {
    'hierarchical': 'Hierarchical structures with clear categories and relationships',
    'visual': 'Visual frameworks such as concept maps or process diagrams',
    'sequential': 'Sequential ordering based on logical progression or timeline',
    'connection': 'Connection-based systems highlighting relationships between concepts',
    'priority': 'Priority-based organization focusing on immediate applicability'
}

q10_map = {
    'quantitative': 'Quantitative analysis of available data and evidence',
    'stakeholder': 'Consideration of impact on stakeholders and team dynamics',
    'ethical': 'Alignment with professional ethics and personal values',
    'practical': 'Assessment of practical outcomes and resource efficiency',
    'innovation': 'Potential for innovation and unique advantages'
}

q11_map = {
    'software': 'Software & Programming',
    'hardware': 'Hardware & Electronics',
    'data': 'Data Analytics',
    'mechanical': 'Mechanical Systems',
    'infrastructure': 'Infrastructure & Built Environment',
    'biomedical': 'Biomedical Applications'
}

q14_map = {
    'optimization': 'Optimization problems improving existing systems and processes',
    'innovation': 'Innovation challenges requiring novel approaches to unsolved problems',
    'analytical': 'Analytical tasks involving complex data interpretation and pattern recognition',
    'development': 'Development work transitioning conceptual designs to functional implementations',
    'interface': 'Interface design creating intuitive connections between technical systems and users'
}

q15_map = {
    'architecture': 'Technical architecture and underlying principles',
    'application': 'Application potential across different contexts',
    'performance': 'Performance metrics and efficiency considerations',
    'experience': 'User experience and accessibility factors',
    'integration': 'Integration capabilities with existing systems'
}

q16_map = {
    'structured': 'Structured with clear processes and guidelines',
    'flexible': 'Flexible with room for creativity and experimentation',
    'collaborative': 'Highly collaborative with frequent team interaction',
    'independent': 'Independent where I can focus deeply on tasks',
    'varied': 'Varied with a mix of different activities and settings'
}

q17_map = {
    'innovation': 'Creating innovative solutions that advance technology',
    'efficiency': 'Optimizing systems for greater efficiency and performance',
    'society': 'Solving problems that directly improve people\'s lives',
    'sustainability': 'Developing sustainable solutions to environmental challenges'
}

q20_map = {
    'innovation': 'Innovation focus and technological leadership',
    'stability': 'Stability with transparent advancement pathways',
    'support': 'Supportive team dynamics and mentorship opportunities',
    'autonomy': 'Professional autonomy and decision-making authority',
    'recognition': 'Recognition systems for contributions and achievements'
}

q22_map = {
    'student': 'Student/No professional experience yet',
    'entry': 'Entry-level (0-2 years)',
    'mid': 'Mid-level (3-5 years)',
    'senior': 'Senior-level (6+ years)'
}

q24_map = {
    'specialist': 'Technical specialist with advanced expertise in a specific domain',
    'leader': 'Project or team leader with management responsibilities',
    'researcher': 'Research position advancing knowledge boundaries in the field',
    'entrepreneur': 'Entrepreneurial role developing new business ventures',
    'strategic': 'Strategic advisor guiding organizational direction and initiatives'
}

# Lifespan context manager for startup/shutdown
@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, encoders
    try:
        model = joblib.load(MODEL_PATH)
        with open(ENCODER_META_PATH) as f:
            encoders = json.load(f)
        logger.info("✅ Model and encoder loaded successfully.")
    except Exception as e:
        logger.error(f"🔥 Model initialization error: {e}")
    yield

# FastAPI setup
app = FastAPI(title="Career Guidance System", lifespan=lifespan)
templates = Jinja2Templates(directory="templates")

# Updated preprocessing function
def preprocess_user_input(user_input, encoders):
    try:
        input_df = pd.DataFrame([user_input])
        categorical = ['q1', 'q2', 'q4', 'q5', 'q6', 'q8', 'q9', 'q10', 'q14', 'q15', 'q16', 'q17', 'q20', 'q22']
        numeric = ['q3', 'q7', 'q13_1', 'q13_2', 'q13_3', 'q13_4', 'q18', 'q19']
        multi = ['q11', 'q21']

        feature_dict = {}

        # One-hot encode categorical features
        for col in categorical:
            val = str(input_df[col].iloc[0])
            for cat in encoders.get(col, {}).get("categories", []):
                feature_dict[f"{col}_{cat}"] = int(val == cat)

        # Multi-select features
        for col in multi:
            raw = input_df[col].iloc[0]
            selected = []
            if isinstance(raw, list):
                selected = raw
            elif isinstance(raw, str):
                selected = [s.strip() for s in raw.split('|') if s.strip()]
            for val in encoders.get(col, {}).get("values", []):
                feature_dict[f"{col}_{val}"] = int(val in selected)

        # Numeric values
        for col in numeric:
            try:
                feature_dict[col] = float(input_df[col].iloc[0])
            except:
                feature_dict[col] = 0.0

        # Convert to DataFrame
        processed = pd.DataFrame([feature_dict])

        # Add missing columns as 0
        for col in encoders['model_columns']:
            if col not in processed.columns:
                processed[col] = 0

        # Ensure correct column order
        processed = processed[encoders['model_columns']]

        return processed

    except Exception as e:
        logger.error(f"⚠️ Preprocessing error: {e}")
        logger.error(traceback.format_exc())
        return pd.DataFrame([[0]*len(encoders['model_columns'])], columns=encoders['model_columns'])


@app.get("/", response_class=HTMLResponse)
async def get_home(request: Request):
    return templates.TemplateResponse("homepage.html", {"request": request})

@app.get("/test", response_class=HTMLResponse)
async def get_test(request: Request):
    return templates.TemplateResponse("check_test.html", {"request": request})

@app.post("/predict")
async def predict_career(request: Request):
    global model, encoders
    
    # Validate model and encoders are loaded
    if model is None or encoders is None:
        return JSONResponse(
            status_code=503,
            content={"error": "Model not loaded. Please try again later."}
        )
    
    try:
        form_data = await request.form()
        user_input = {}

        # Parse form fields
        for k, v in form_data.items():
            if k.endswith('[]'):
                user_input[k[:-2]] = form_data.getlist(k)
            else:
                user_input[k] = v

        # Explicit multi-select fields
        user_input['q11'] = form_data.getlist('q11') if 'q11' in form_data else []
        
        # Handle q21 - skills field properly
        q21_value = form_data.get('q21', '')
        if q21_value:
            # Split by pipe and filter empty values
            user_input['q21'] = [s.strip() for s in q21_value.split('|') if s.strip()]
        else:
            user_input['q21'] = []

        # Convert numeric fields safely with validation
        for key in ['q3', 'q7', 'q13_1', 'q13_2', 'q13_3', 'q13_4', 'q18', 'q19']:
            try:
                value = int(user_input.get(key, 0))
                # Validate numeric ranges (assuming 1-10 scale for sliders, 1-5 for ratings)
                if key in ['q3', 'q7', 'q18', 'q19']:
                    user_input[key] = max(1, min(10, value))
                else:
                    user_input[key] = max(1, min(5, value))
            except (ValueError, TypeError):
                logger.warning(f"Invalid value for {key}, using default 0")
                user_input[key] = 0
        
        # Validate required fields
        required_fields = ['q1', 'q2', 'q4', 'q5', 'q6', 'q8', 'q9', 'q10', 'q14', 'q15', 'q16', 'q17', 'q20', 'q22', 'q24']
        missing_fields = [field for field in required_fields if not user_input.get(field)]
        
        if missing_fields:
            logger.warning(f"Missing required fields: {missing_fields}")
            return JSONResponse(
                status_code=400,
                content={"error": "Missing required fields.", "fields": missing_fields}
            )
        
        # Validate q11 has at least one selection
        if not user_input.get('q11') or len(user_input['q11']) == 0:
            logger.warning("No interests selected for q11")
            return JSONResponse(
                status_code=400,
                content={"error": "Please select at least one area of interest."}
            )

        # Apply mappings to convert short values to full text descriptions
        user_input['q1'] = q1_map.get(user_input.get('q1', ''), user_input.get('q1', ''))
        user_input['q2'] = q2_map.get(user_input.get('q2', ''), user_input.get('q2', ''))
        user_input['q4'] = q4_map.get(user_input.get('q4', ''), user_input.get('q4', ''))
        user_input['q5'] = q5_map.get(user_input.get('q5', ''), user_input.get('q5', ''))
        user_input['q6'] = q6_map.get(user_input.get('q6', ''), user_input.get('q6', ''))
        user_input['q8'] = q8_map.get(user_input.get('q8', ''), user_input.get('q8', ''))
        user_input['q9'] = q9_map.get(user_input.get('q9', ''), user_input.get('q9', ''))
        user_input['q10'] = q10_map.get(user_input.get('q10', ''), user_input.get('q10', ''))
        user_input['q14'] = q14_map.get(user_input.get('q14', ''), user_input.get('q14', ''))
        user_input['q15'] = q15_map.get(user_input.get('q15', ''), user_input.get('q15', ''))
        user_input['q16'] = q16_map.get(user_input.get('q16', ''), user_input.get('q16', ''))
        user_input['q17'] = q17_map.get(user_input.get('q17', ''), user_input.get('q17', ''))
        user_input['q20'] = q20_map.get(user_input.get('q20', ''), user_input.get('q20', ''))
        user_input['q22'] = q22_map.get(user_input.get('q22', ''), user_input.get('q22', ''))
        user_input['q24'] = q24_map.get(user_input.get('q24', ''), user_input.get('q24', ''))
        
        # Map the multi-select field (q11) values
        if isinstance(user_input['q11'], list):
            user_input['q11'] = [q11_map.get(item, item) for item in user_input['q11']]

        logger.info(f"Processing prediction request with {len(user_input)} input fields")
        logger.debug(f"User input: {user_input}")

        # Preprocess and predict
        processed_input = preprocess_user_input(user_input, encoders)
        logger.info(f"✅ Processed input shape: {processed_input.shape}")

        probabilities = model.predict_proba(processed_input)[0]
        target_classes = encoders['target']['classes']

        # Create ranked list with unique career suggestions
        ranked = sorted(
            [(target_classes[i], float(probabilities[i])) for i in range(len(probabilities))],
            key=lambda x: x[1], reverse=True
        )

        # Filter to ensure unique career suggestions (remove duplicates)
        seen_careers = set()
        unique_ranked = []
        for career, conf in ranked:
            if career not in seen_careers:
                seen_careers.add(career)
                unique_ranked.append((career, conf))
        
        # Get top 3 unique suggestions
        top = unique_ranked[:3]

        results = []
        for career, conf in top:
            info = encoders['career_info'].get(career, {
                'career_description': 'No description available.',
                'recommended_courses': '',
                'resource_categories': ''
            })
            
            # Split courses and resources, ensuring they're unique and non-empty
            courses = []
            if info.get('recommended_courses'):
                courses = list(dict.fromkeys([c.strip() for c in info['recommended_courses'].split('|') if c.strip()]))
            
            resources = []
            if info.get('resource_categories'):
                resources = list(dict.fromkeys([r.strip() for r in info['resource_categories'].split('|') if r.strip()]))
            
            results.append({
                "career": career,
                "confidence": f"{conf:.2%}",
                "description": info.get('career_description', 'No description available.'),
                "courses": courses,
                "resources": resources
            })

        return JSONResponse(content={"careers": results})

    except ValueError as e:
        logger.warning(f"⚠️ Validation error: {e}")
        logger.debug(traceback.format_exc())
        return JSONResponse(
            status_code=400,
            content={"error": "Invalid input data.", "detail": str(e)}
        )
    except KeyError as e:
        logger.warning(f"⚠️ Missing required field: {e}")
        logger.debug(traceback.format_exc())
        return JSONResponse(
            status_code=400,
            content={"error": "Missing required field.", "detail": str(e)}
        )
    except Exception as e:
        logger.error(f"🔥 Prediction error: {e}")
        logger.error(traceback.format_exc())
        return JSONResponse(
            status_code=500,
            content={"error": "Prediction failed. Please try again.", "detail": str(e)}
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)