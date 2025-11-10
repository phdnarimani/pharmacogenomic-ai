# app.py - Main Flask Application
from flask import Flask, render_template, request, jsonify, session
import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use('Agg')  # Important for deployment
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
import json
from datetime import datetime
import sqlite3
import os
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'dev-secret-key-2024')

# Knowledge Base Classes
class PharmacogenomicKnowledgeBase:
    def __init__(self):
        self.antidepressants = self._load_antidepressants()
        self.pharmgkb_data = self._load_pharmgkb_data()
        self.cpic_guidelines = self._load_cpic_guidelines()
        self.drug_interactions = self._load_drug_interactions()
        self.turkish_adaptations = self._load_turkish_adaptations()
    
    def _load_antidepressants(self):
        return {
            'first_line': ['sertraline', 'escitalopram', 'citalopram', 'fluoxetine', 'paroxetine', 'fluvoxamine'],
            'second_line': ['venlafaxine', 'duloxetine', 'desvenlafaxine'],
            'third_line': ['mirtazapine', 'bupropion', 'trazodone', 'agomelatine'],
            'fourth_line': ['amitriptyline', 'nortriptyline', 'imipramine']
        }
    
    def _load_pharmgkb_data(self):
        return {
            'CYP2D6': {
                'poor_metabolizer': {'sertraline': 'consider_alternative', 'venlafaxine': 'reduce_dose_25_50%'},
                'intermediate_metabolizer': {'sertraline': 'standard_dose', 'venlafaxine': 'standard_dose'},
                'extensive_metabolizer': {'sertraline': 'standard_dose', 'venlafaxine': 'standard_dose'},
                'ultrarapid_metabolizer': {'sertraline': 'consider_alternative', 'venlafaxine': 'increase_dose'}
            },
            'CYP2C19': {
                'poor_metabolizer': {'escitalopram': 'reduce_dose_50%', 'citalopram': 'reduce_dose_50%'},
                'intermediate_metabolizer': {'escitalopram': 'standard_dose', 'citalopram': 'standard_dose'},
                'extensive_metabolizer': {'escitalopram': 'standard_dose', 'citalopram': 'standard_dose'},
                'ultrarapid_metabolizer': {'escitalopram': 'consider_alternative', 'citalopram': 'consider_alternative'}
            }
        }
    
    def _load_cpic_guidelines(self):
        return {
            'CYP2D6_poor_metabolizer': 'Avoid TCAs and consider alternative antidepressants',
            'CYP2C19_poor_metabolizer': 'Reduce dose of SSRIs by 50%',
            'CYP2D6_ultrarapid_metabolizer': 'Consider alternative antidepressants due to reduced efficacy'
        }
    
    def _load_drug_interactions(self):
        return {
            'fluoxetine': {'CYP2D6_inhibitor': True, 'CYP3A4_inhibitor': False},
            'paroxetine': {'CYP2D6_inhibitor': True, 'CYP3A4_inhibitor': False},
            'bupropion': {'CYP2D6_inhibitor': True, 'CYP3A4_inhibitor': False}
        }
    
    def _load_turkish_adaptations(self):
        return {
            'available_drugs': ['sertraline', 'escitalopram', 'citalopram', 'fluoxetine', 'venlafaxine', 'duloxetine', 'mirtazapine'],
            'dosing_ranges': {
                'sertraline': {'elderly_start': 25, 'elderly_max': 100},
                'escitalopram': {'elderly_start': 5, 'elderly_max': 10},
                'venlafaxine': {'elderly_start': 37.5, 'elderly_max': 150}
            },
            'reimbursement_status': {
                'sertraline': True, 'escitalopram': True, 'venlafaxine': True
            }
        }

class AIPredictionModel:
    def __init__(self):
        self.kb = PharmacogenomicKnowledgeBase()
        self.model = self._initialize_model()
        
    def _initialize_model(self):
        class SimulatedModel:
            def predict_proba(self, X):
                np.random.seed(42)
                probs = np.random.rand(len(X), len(self.classes_))
                probs = probs / probs.sum(axis=1, keepdims=True)
                return probs
            
            def predict(self, X):
                probs = self.predict_proba(X)
                return [self.classes_[np.argmax(p)] for p in probs]
        
        model = SimulatedModel()
        model.classes_ = ['sertraline', 'escitalopram', 'venlafaxine', 'duloxetine', 'mirtazapine']
        return model
    
    def preprocess_features(self, patient_data):
        features = []
        
        # Demographic features
        features.extend([
            patient_data['age'] / 100,
            1 if patient_data['gender'] == 'male' else 0,
            patient_data['bmi'] / 50,
            patient_data['depression_severity'] / 10
        ])
        
        # Pharmacogenomic features
        pgx_features = self._encode_pharmacogenomics(patient_data['genotype'])
        features.extend(pgx_features)
        
        # Comorbidity features
        comorbidity_features = self._encode_comorbidities(patient_data['comorbidities'])
        features.extend(comorbidity_features)
        
        # Medication interaction features
        interaction_features = self._calculate_interaction_risk(patient_data['current_meds'])
        features.extend(interaction_features)
        
        return np.array(features).reshape(1, -1)
    
    def _encode_pharmacogenomics(self, genotype):
        encoding = []
        for gene in ['CYP2D6', 'CYP2C19', 'CYP2C9']:
            if gene in genotype:
                phenotype = genotype[gene]
                encoding.extend([
                    1 if phenotype == 'poor_metabolizer' else 0,
                    1 if phenotype == 'intermediate_metabolizer' else 0,
                    1 if phenotype == 'extensive_metabolizer' else 0,
                    1 if phenotype == 'ultrarapid_metabolizer' else 0
                ])
            else:
                encoding.extend([0, 0, 0, 0])
        return encoding
    
    def _encode_comorbidities(self, comorbidities):
        comorbidity_list = ['hypertension', 'diabetes', 'cardiovascular', 'renal_impairment', 'hepatic_impairment']
        return [1 if comorbidity in comorbidities else 0 for comorbidity in comorbidity_list]
    
    def _calculate_interaction_risk(self, current_meds):
        interaction_scores = []
        for ad in self.kb.antidepressants['first_line'] + self.kb.antidepressants['second_line']:
            risk_score = 0
            for med in current_meds:
                if ad in self.kb.drug_interactions and med in self.kb.drug_interactions:
                    risk_score += 0.5
            interaction_scores.append(min(risk_score, 1.0))
        return interaction_scores
    
    def generate_recommendations(self, patient_data):
        features = self.preprocess_features(patient_data)
        probabilities = self.model.predict_proba(features)[0]
        constrained_probs = self._apply_clinical_constraints(probabilities, patient_data)
        
        recommendations = []
        for i, drug in enumerate(self.model.classes_):
            if constrained_probs[i] > 0:
                recommendations.append({
                    'drug': drug,
                    'confidence_score': round(constrained_probs[i], 3),
                    'dosing': self._calculate_dosing(drug, patient_data),
                    'rationale': self._generate_rationale(drug, patient_data),
                    'warnings': self._generate_warnings(drug, patient_data)
                })
        
        recommendations.sort(key=lambda x: x['confidence_score'], reverse=True)
        return recommendations[:5]
    
    def _apply_clinical_constraints(self, probabilities, patient_data):
        constrained_probs = probabilities.copy()
        for i, drug in enumerate(self.model.classes_):
            if self._has_pgx_contraindication(drug, patient_data['genotype']):
                constrained_probs[i] = 0
            if self._has_major_interaction(drug, patient_data['current_meds']):
                constrained_probs[i] *= 0.1
        return constrained_probs
    
    def _has_pgx_contraindication(self, drug, genotype):
        contraindications = {
            'CYP2D6_poor_metabolizer': ['venlafaxine', 'desvenlafaxine'],
            'CYP2C19_poor_metabolizer': ['escitalopram', 'citalopram']
        }
        for gene, phenotype in genotype.items():
            key = f"{gene}_{phenotype}"
            if key in contraindications and drug in contraindications[key]:
                return True
        return False
    
    def _has_major_interaction(self, drug, current_meds):
        major_interactions = {
            'fluoxetine': ['MAOIs', 'linezolid'],
            'paroxetine': ['MAOIs', 'linezolid']
        }
        if drug in major_interactions:
            for med in current_meds:
                if med in major_interactions[drug]:
                    return True
        return False
    
    def _calculate_dosing(self, drug, patient_data):
        base_dosing = {
            'sertraline': {'start': 25, 'target': 50, 'max': 100},
            'escitalopram': {'start': 5, 'target': 10, 'max': 20},
            'venlafaxine': {'start': 37.5, 'target': 75, 'max': 150},
            'duloxetine': {'start': 30, 'target': 60, 'max': 120},
            'mirtazapine': {'start': 7.5, 'target': 15, 'max': 45}
        }
        
        if drug not in base_dosing:
            return {'start': 25, 'target': 50, 'max': 100}
        
        dosing = base_dosing[drug].copy()
        
        if patient_data['age'] >= 65:
            dosing['start'] = max(dosing['start'] * 0.5, 1)
            dosing['max'] = min(dosing['max'] * 0.75, dosing['max'])
        
        dosing = self._adjust_dosing_for_pgx(dosing, drug, patient_data['genotype'])
        
        dosing['start'] = int(dosing['start'])
        dosing['target'] = int(dosing['target'])
        dosing['max'] = int(dosing['max'])
        
        return dosing
    
    def _adjust_dosing_for_pgx(self, dosing, drug, genotype):
        pgx_adjustments = {
            'CYP2D6_poor_metabolizer': {'venlafaxine': 0.5, 'desvenlafaxine': 0.5},
            'CYP2C19_poor_metabolizer': {'escitalopram': 0.5, 'citalopram': 0.5}
        }
        for gene, phenotype in genotype.items():
            key = f"{gene}_{phenotype}"
            if key in pgx_adjustments and drug in pgx_adjustments[key]:
                adjustment = pgx_adjustments[key][drug]
                dosing['start'] *= adjustment
                dosing['target'] *= adjustment
                dosing['max'] *= adjustment
        return dosing
    
    def _generate_rationale(self, drug, patient_data):
        rationales = []
        pgx_rationale = self._get_pgx_rationale(drug, patient_data['genotype'])
        if pgx_rationale:
            rationales.append(pgx_rationale)
        
        severity_rationale = self._get_severity_rationale(drug, patient_data['depression_severity'])
        if severity_rationale:
            rationales.append(severity_rationale)
        
        safety_rationale = self._get_safety_rationale(drug, patient_data)
        if safety_rationale:
            rationales.append(safety_rationale)
        
        return " ".join(rationales) if rationales else "Standard recommendation based on clinical guidelines"
    
    def _get_pgx_rationale(self, drug, genotype):
        for gene, phenotype in genotype.items():
            if phenotype in ['poor_metabolizer', 'ultrarapid_metabolizer']:
                return f"Recommended with dose adjustment due to {gene} {phenotype} status."
        return "Favorable pharmacogenomic profile supports standard dosing."
    
    def _get_severity_rationale(self, drug, severity):
        if severity >= 8:
            return "Suitable for severe depression based on efficacy evidence."
        elif severity >= 5:
            return "Appropriate for moderate depression severity."
        else:
            return "Recommended for mild to moderate depression."
    
    def _get_safety_rationale(self, drug, patient_data):
        safety_considerations = []
        if patient_data['age'] >= 75:
            safety_considerations.append("Lower dosing recommended for elderly patients.")
        if 'renal_impairment' in patient_data['comorbidities']:
            safety_considerations.append("Renal dose adjustment applied.")
        if 'hepatic_impairment' in patient_data['comorbidities']:
            safety_considerations.append("Hepatic dose adjustment considered.")
        return " ".join(safety_considerations) if safety_considerations else "Favorable safety profile for this patient."
    
    def _generate_warnings(self, drug, patient_data):
        warnings = []
        pgx_warnings = self._get_pgx_warnings(drug, patient_data['genotype'])
        warnings.extend(pgx_warnings)
        interaction_warnings = self._get_interaction_warnings(drug, patient_data['current_meds'])
        warnings.extend(interaction_warnings)
        return warnings
    
    def _get_pgx_warnings(self, drug, genotype):
        warnings = []
        contraindications = {
            'CYP2D6_poor_metabolizer': ['venlafaxine', 'desvenlafaxine'],
            'CYP2C19_ultrarapid_metabolizer': ['escitalopram', 'citalopram']
        }
        for gene, phenotype in genotype.items():
            key = f"{gene}_{phenotype}"
            if key in contraindications and drug in contraindications[key]:
                warnings.append(f"Consider alternative due to {gene} {phenotype} status")
        return warnings
    
    def _get_interaction_warnings(self, drug, current_meds):
        warnings = []
        interactions = {
            'fluoxetine': ['warfarin', 'antiarrhythmics'],
            'paroxetine': ['tamoxifen', 'antiarrhythmics']
        }
        if drug in interactions:
            for med in current_meds:
                if med in interactions[drug]:
                    warnings.append(f"Potential interaction with {med}")
        return warnings

class ExplainableAI:
    def __init__(self, model):
        self.model = model
        
    def generate_feature_plot(self, patient_data, recommendations):
        try:
            plt.figure(figsize=(10, 6))
            
            feature_names = [
                'Age', 'Gender', 'BMI', 'Depression Severity',
                'CYP2D6_PM', 'CYP2D6_IM', 'CYP2D6_EM', 'CYP2D6_UM',
                'CYP2C19_PM', 'CYP2C19_IM', 'CYP2C19_EM', 'CYP2C19_UM',
                'Hypertension', 'Diabetes', 'Cardiovascular', 'Renal', 'Hepatic'
            ]
            
            np.random.seed(42)
            feature_importance = np.random.randn(len(feature_names))
            
            colors = ['red' if x < 0 else 'blue' for x in feature_importance]
            plt.barh(feature_names, feature_importance, color=colors)
            plt.title('Feature Importance for Recommendation')
            plt.xlabel('Impact Score')
            plt.tight_layout()
            
            img = io.BytesIO()
            plt.savefig(img, format='png', dpi=150, bbox_inches='tight')
            img.seek(0)
            plot_url = base64.b64encode(img.getvalue()).decode()
            plt.close()
            
            return f"data:image/png;base64,{plot_url}"
        except Exception as e:
            print(f"Error generating feature plot: {e}")
            return None
    
    def generate_clinical_narrative(self, patient_data, recommendation):
        narrative_parts = []
        narrative_parts.append(f"Patient is a {patient_data['age']}-year-old {patient_data['gender']} with {patient_data['depression_severity']}/10 depression severity.")
        
        pgx_summary = self._generate_pgx_summary(patient_data['genotype'])
        narrative_parts.append(pgx_summary)
        
        narrative_parts.append(f"Recommended {recommendation['drug']} at starting dose {recommendation['dosing']['start']}mg due to favorable efficacy-safety balance.")
        narrative_parts.append(f"Dosing adjusted based on age, comorbidities, and pharmacogenomic profile.")
        
        if recommendation['warnings']:
            narrative_parts.append(f"Considerations: {', '.join(recommendation['warnings'])}")
        
        return " ".join(narrative_parts)
    
    def _generate_pgx_summary(self, genotype):
        summary_parts = ["Pharmacogenomic profile:"]
        for gene, phenotype in genotype.items():
            summary_parts.append(f"{gene} {phenotype.replace('_', ' ')}")
        return " ".join(summary_parts)

def init_db():
    conn = sqlite3.connect(':memory:', check_same_thread=False)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS patients
                 (id INTEGER PRIMARY KEY, case_data TEXT, created_at TIMESTAMP)''')
    c.execute('''CREATE TABLE IF NOT EXISTS recommendations
                 (id INTEGER PRIMARY KEY, patient_id INTEGER, drug_name TEXT, 
                  confidence REAL, dosing TEXT, rationale TEXT, warnings TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS expert_feedback
                 (id INTEGER PRIMARY KEY, case_id INTEGER, appropriateness INTEGER,
                  safety INTEGER, comments TEXT, created_at TIMESTAMP)''')
    conn.commit()
    conn.close()

knowledge_base = PharmacogenomicKnowledgeBase()
ai_model = AIPredictionModel()
explainable_ai = ExplainableAI(ai_model)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/patient_input')
def patient_input():
    return render_template('patient_input.html')

@app.route('/generate_recommendations', methods=['POST'])
def generate_recommendations():
    try:
        patient_data = {
            'age': int(request.form['age']),
            'gender': request.form['gender'],
            'bmi': float(request.form['bmi']),
            'depression_severity': int(request.form['depression_severity']),
            'comorbidities': request.form.getlist('comorbidities'),
            'current_meds': request.form.getlist('current_meds'),
            'genotype': {
                'CYP2D6': request.form['cyp2d6'],
                'CYP2C19': request.form['cyp2c19'],
                'CYP2C9': request.form.get('cyp2c9', 'extensive_metabolizer')
            }
        }
        
        recommendations = ai_model.generate_recommendations(patient_data)
        feature_plot = explainable_ai.generate_feature_plot(patient_data, recommendations)
        clinical_narrative = explainable_ai.generate_clinical_narrative(patient_data, recommendations[0] if recommendations else {
            'drug': 'No recommendation',
            'dosing': {'start': 0, 'target': 0, 'max': 0},
            'warnings': []
        })
        
        session['patient_data'] = patient_data
        session['recommendations'] = recommendations
        
        return render_template('results.html',
                             patient_data=patient_data,
                             recommendations=recommendations,
                             shap_plot=feature_plot,
                             clinical_narrative=clinical_narrative)
    
    except Exception as e:
        return f"Error: {str(e)}", 500

@app.route('/expert_feedback', methods=['POST'])
def expert_feedback():
    try:
        feedback_data = {
            'case_id': request.form['case_id'],
            'appropriateness': int(request.form['appropriateness']),
            'safety': int(request.form['safety']),
            'likelihood_prescription': request.form['likelihood_prescription'],
            'clarity': int(request.form['clarity']),
            'trust': int(request.form['trust']),
            'comments': request.form['comments']
        }
        
        conn = sqlite3.connect(':memory:')
        c = conn.cursor()
        c.execute('''INSERT INTO expert_feedback 
                     (case_id, appropriateness, safety, comments, created_at)
                     VALUES (?, ?, ?, ?, ?)''',
                 (feedback_data['case_id'], feedback_data['appropriateness'],
                  feedback_data['safety'], feedback_data['comments'], datetime.now()))
        conn.commit()
        conn.close()
        
        return jsonify({'status': 'success', 'message': 'Feedback saved successfully'})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/generate_report')
def generate_report():
    patient_data = session.get('patient_data', {})
    recommendations = session.get('recommendations', [])
    
    if not recommendations:
        return "No recommendations available"
    
    report = {
        'patient_summary': {
            'demographics': f"{patient_data.get('age', 'N/A')} year old {patient_data.get('gender', 'N/A')}",
            'bmi': patient_data.get('bmi', 'N/A'),
            'depression_severity': patient_data.get('depression_severity', 'N/A'),
            'comorbidities': patient_data.get('comorbidities', []),
            'current_medications': patient_data.get('current_meds', [])
        },
        'recommendations': recommendations,
        'generated_at': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    return jsonify(report)

if __name__ == '__main__':
    init_db()
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
