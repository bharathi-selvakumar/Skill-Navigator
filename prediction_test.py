# prediction_test.py
import requests
import json
import random

# Server URL
url = "http://localhost:8000/predict"

# Test cases with different inputs
test_cases = [
    {
        "name": "Technical Profile",
        "data": {
            "q1": "Analytical problem solving with structured approach",
            "q2": "Technology",
            "q3": 5,
            "q4": "Programming",
            "q5": "Technical",
            "q6": "Tech startups",
            "q7": 4,
            "q8": "Math and Logic",
            "q9": "Software Development",
            "q10": "Coding",
            "q11": ["Algorithms", "Programming"],
            "q12": "Yes",
            "q13_1": 5,
            "q13_2": 2,
            "q13_3": 5,
            "q13_4": 3,
            "q14": "Technical",
            "q15": "Data",
            "q16": "Backend",
            "q17": "Technical",
            "q18": 4,
            "q19": 3,
            "q20": "Masters in Computer Science",
            "q21": ["Software Development", "Technical Writing"],
            "q22": "Yes",
            "q23": "sample@example.com"
        }
    },
    {
        "name": "Creative Profile",
        "data": {
            "q1": "Creative brainstorming to generate innovative solutions",
            "q2": "Design",
            "q3": 3,
            "q4": "Visual Design",
            "q5": "Creative",
            "q6": "Design studios",
            "q7": 2,
            "q8": "Art and Design",
            "q9": "User Experience",
            "q10": "Design Thinking",
            "q11": ["Visual Design", "User Experience"],
            "q12": "No",
            "q13_1": 2,
            "q13_2": 5,
            "q13_3": 3,
            "q13_4": 4,
            "q14": "Creative",
            "q15": "User Experience",
            "q16": "Frontend",
            "q17": "Creative",
            "q18": 3,
            "q19": 4,
            "q20": "Bachelor in Design",
            "q21": ["User Research", "Visual Design"],
            "q22": "No",
            "q23": "creative@example.com"
        }
    },
    {
        "name": "Environmental Profile",
        "data": {
            "q1": "Collaborative discussion to incorporate diverse perspectives",
            "q2": "Environment",
            "q3": 4,
            "q4": "Environmental Science",
            "q5": "Analytical",
            "q6": "Environmental organizations",
            "q7": 5,
            "q8": "Science",
            "q9": "Environmental Conservation",
            "q10": "Sustainability",
            "q11": ["Environmental Science", "Conservation"],
            "q12": "Yes",
            "q13_1": 4,
            "q13_2": 3,
            "q13_3": 4,
            "q13_4": 4,
            "q14": "Field Work",
            "q15": "Environmental Impact",
            "q16": "Research",
            "q17": "Analytical",
            "q18": 5,
            "q19": 3,
            "q20": "Masters in Environmental Engineering",
            "q21": ["Research", "Policy"],
            "q22": "Yes",
            "q23": "environment@example.com"
        }
    },
    {
        "name": "Random Profile",
        "data": {
            # Generate random data
            "q1": random.choice(["Analytical problem solving with structured approach", 
                              "Creative brainstorming to generate innovative solutions",
                              "Collaborative discussion to incorporate diverse perspectives"]),
            "q2": random.choice(["Technology", "Design", "Environment", "Business"]),
            "q3": random.randint(1, 5),
            "q4": random.choice(["Programming", "Visual Design", "Environmental Science", "Marketing"]),
            "q5": random.choice(["Technical", "Creative", "Analytical", "Strategic"]),
            "q6": random.choice(["Tech startups", "Design studios", "Environmental organizations", "Corporations"]),
            "q7": random.randint(1, 5),
            "q8": random.choice(["Math and Logic", "Art and Design", "Science", "Communication"]),
            "q9": random.choice(["Software Development", "User Experience", "Environmental Conservation", "Digital Marketing"]),
            "q10": random.choice(["Coding", "Design Thinking", "Sustainability", "Strategy"]),
            "q11": random.sample(["Algorithms", "Programming", "Visual Design", "User Experience", 
                               "Environmental Science", "Conservation", "Analytics", "Strategy"], 2),
            "q12": random.choice(["Yes", "No"]),
            "q13_1": random.randint(1, 5),
            "q13_2": random.randint(1, 5),
            "q13_3": random.randint(1, 5),
            "q13_4": random.randint(1, 5),
            "q14": random.choice(["Technical", "Creative", "Field Work", "Strategic"]),
            "q15": random.choice(["Data", "User Experience", "Environmental Impact", "Market Analysis"]),
            "q16": random.choice(["Backend", "Frontend", "Research", "Strategy"]),
            "q17": random.choice(["Technical", "Creative", "Analytical", "Strategic"]),
            "q18": random.randint(1, 5),
            "q19": random.randint(1, 5),
            "q20": random.choice(["Masters in Computer Science", "Bachelor in Design", 
                               "Masters in Environmental Engineering", "MBA"]),
            "q21": random.sample(["Software Development", "Technical Writing", "User Research", 
                                "Visual Design", "Research", "Policy", "Analytics", "Strategy"], 2),
            "q22": random.choice(["Yes", "No"]),
            "q23": "random@example.com"
        }
    }
]

# Run tests
results = []
for test in test_cases:
    print(f"\nTesting {test['name']}...")
    try:
        response = requests.post(url, data=test['data'])
        if response.status_code == 200:
            prediction = response.json()
            print(f"Prediction: {prediction['career']}")
            print(f"Confidence: {prediction['confidence']}")
            
            # Add to results
            results.append({
                "profile": test['name'],
                "career": prediction['career'],
                "confidence": prediction['confidence'],
                "status": "Success"
            })
            
            # Print debug info if available
            if 'debug_info' in prediction:
                print("\nClass Probabilities:")
                for career, prob in prediction['debug_info']['class_probabilities'].items():
                    print(f"  {career}: {prob:.1%}")
                
                print("\nNon-zero features:")
                print(f"  {prediction['debug_info']['non_zero_features']}")
        else:
            print(f"Error: {response.status_code}")
            print(response.text)
            results.append({
                "profile": test['name'],
                "status": f"Error {response.status_code}",
                "message": response.text
            })
    except Exception as e:
        print(f"Exception: {str(e)}")
        results.append({
            "profile": test['name'],
            "status": "Exception",
            "message": str(e)
        })

# Summary
print("\n\n=== SUMMARY ===")
for result in results:
    if "career" in result:
        print(f"{result['profile']}: {result['career']} ({result['confidence']})")
    else:
        print(f"{result['profile']}: {result['status']} - {result.get('message', '')}")

# Save results
with open("prediction_test_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nResults saved to prediction_test_results.json")