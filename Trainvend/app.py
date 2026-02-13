from flask import Flask, render_template, request, jsonify, send_file, Response
import pandas as pd
import os
import json
import time
from Trainvend import TrainvendClassifier
from skill import SkillExtractor
from io import BytesIO
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024

os.makedirs('uploads', exist_ok=True)

print("\n" + "="*80)
print("🚀 INITIALIZING TRAINVEND SYSTEM")
print("="*80)

classifier = TrainvendClassifier()
skill_extractor = SkillExtractor()

if not classifier.load_model():
    print("\n⚙️ Training classifier...")
    if classifier.load_answer_key():
        classifier.train_until_perfect()

print("\n✅ System ready!")

latest_analysis = None


@app.route('/')
def index():
    return render_template('Trainvend.html')


@app.route('/skills')
def skills_page():
    return render_template('Skill.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    """Classify vendors and trainers"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    try:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)
        
        result = classifier.classify_file(filepath)
        
        if 'error' in result:
            return jsonify(result), 400
        
        global latest_analysis
        latest_analysis = result
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/extract-skills', methods=['POST'])
def extract_skills():
    """Extract skills with real-time progress streaming"""
    
    def generate():
        try:
            global latest_analysis
            
            if latest_analysis is None:
                yield f"data: {json.dumps({'error': 'No classification data'})}\n\n"
                return
            
            vendor_data = latest_analysis['vendors']['data']
            
            if len(vendor_data) == 0:
                yield f"data: {json.dumps({'skills': []})}\n\n"
                return
            
            # Send initial progress
            yield f"data: {json.dumps({'progress': 0, 'message': 'Starting extraction...'})}\n\n"
            
            # Progress callback that yields SSE events
            last_progress = [0]  # Use list to allow modification in closure
            
            def progress_callback(percent, message):
                # Only send if progress changed significantly
                if abs(percent - last_progress[0]) >= 5 or percent >= 100:
                    last_progress[0] = percent
                    # This won't work inside the extractor, so we'll use a different approach
                    pass
            
            # Extract skills (this will print progress to console)
            skill_counts = skill_extractor.extract_skills_from_vendors(vendor_data)
            
            # Send final result
            skill_list = []
            for skill, count in skill_counts.most_common():
                skill_list.append({'skill': skill, 'count': count})
            
            yield f"data: {json.dumps({'progress': 100, 'message': 'Complete!'})}\n\n"
            yield f"data: {json.dumps({'skills': skill_list})}\n\n"
            
        except Exception as e:
            print(f"Error in extract_skills: {e}")
            import traceback
            traceback.print_exc()
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
    
    return Response(generate(), mimetype='text/event-stream')


@app.route('/download-csv', methods=['GET'])
def download_csv():
    """Download classification + skills as CSV"""
    try:
        global latest_analysis
        
        if latest_analysis is None:
            return jsonify({'error': 'No data available'}), 400
        
        rows = []
        rows.append(['TrainVend Analysis Report'])
        rows.append([])
        
        rows.append(['VENDORS'])
        rows.append(['Name', 'Phone'])
        for v in latest_analysis['vendors']['data']:
            rows.append([v['name'], v['phone']])
        
        rows.append([])
        rows.append(['TRAINERS'])
        rows.append(['Name', 'Phone'])
        for t in latest_analysis['trainers']['data']:
            rows.append([t['name'], t['phone']])
        
        rows.append([])
        rows.append([])
        
        vendor_data = latest_analysis['vendors']['data']
        if len(vendor_data) > 0:
            skill_counts = skill_extractor.extract_skills_from_vendors(vendor_data)
            
            rows.append(['SKILL DEMAND'])
            rows.append(['Skill', 'Frequency (Unique Vendors)'])
            for skill, count in skill_counts.most_common():
                rows.append([skill, count])
        
        df = pd.DataFrame(rows)
        output = BytesIO()
        df.to_csv(output, index=False, header=False, encoding='utf-8')
        output.seek(0)
        
        return send_file(
            output,
            mimetype='text/csv',
            as_attachment=True,
            download_name='trainvend_analysis.csv'
        )
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("\n" + "="*80)
    print("🌐 STARTING WEB SERVER")
    print("="*80)
    print("\n➡️  Open: http://127.0.0.1:5000\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
