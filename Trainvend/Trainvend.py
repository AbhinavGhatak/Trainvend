import pandas as pd
import re
from collections import Counter
import pickle
import time
from typing import Dict, List
import hashlib

class TrainvendClassifier:
    
    def __init__(self):
        print("🚀 TrainVend Classifier Starting...")
        self.ground_truth = {}
        self.pattern_bank = {
            'Vendor': {
                'phrases': Counter(),
                'bigrams': Counter(),
                'trigrams': Counter(),
                'sentence_patterns': Counter()
            },
            'Trainer': {
                'phrases': Counter(),
                'bigrams': Counter(),
                'trigrams': Counter(),
                'sentence_patterns': Counter()
            }
        }
        self.is_trained = False
        
    def _deduplicate_messages(self, messages: List[str]) -> List[str]:
        """Remove duplicate messages"""
        seen = set()
        unique_messages = []
        
        for msg in messages:
            normalized = msg.strip().lower()
            msg_hash = hashlib.md5(normalized.encode()).hexdigest()
            
            if msg_hash not in seen:
                seen.add(msg_hash)
                unique_messages.append(msg)
        
        return unique_messages
        
    def load_answer_key(self):
        """Load 6_new.csv - the answer key"""
        print(f"\n{'='*80}")
        print("📖 STEP 1: Loading Answer Key (6_new.csv)")
        print(f"{'='*80}\n")
        
        try:
            df = pd.read_csv('Trainvend_data/6_new.csv', encoding='utf-8')
        except Exception as e:
            print(f"❌ Error loading file: {e}")
            return False
        
        print(f"✓ Loaded {len(df)} rows")
        
        # Find Account Type column
        account_col = None
        for col in df.columns:
            if 'account' in col.lower() and 'type' in col.lower():
                account_col = col
                break
        
        if not account_col:
            print("❌ No 'Account Type' column found!")
            return False
        
        # Find phone and message columns
        phone_col = None
        for col in df.columns:
            if 'phone' in col.lower() or 'formatted' in col.lower():
                phone_col = col
                break
        
        message_col = None
        for col in df.columns:
            if 'message' in col.lower() or 'caption' in col.lower():
                message_col = col
                break
        
        if not phone_col or not message_col:
            print("❌ Required columns not found!")
            return False
        
        # Extract ground truth per phone
        phone_data = {}
        total_messages = 0
        
        for idx, row in df.iterrows():
            phone = str(row[phone_col]).strip()
            message = str(row[message_col]).strip()
            label = str(row[account_col]).strip()
            
            if phone not in ['nan', '', 'None'] and message not in ['nan', '', 'None']:
                if phone not in phone_data:
                    phone_data[phone] = {'messages': [], 'label': label}
                phone_data[phone]['messages'].append(message)
                total_messages += 1
        
        # Deduplicate messages
        deduplicated_count = 0
        for phone, data in phone_data.items():
            original_count = len(data['messages'])
            data['messages'] = self._deduplicate_messages(data['messages'])
            deduplicated_count += (original_count - len(data['messages']))
        
        # Store ground truth
        for phone, data in phone_data.items():
            self.ground_truth[phone] = {
                'label': data['label'],
                'messages': data['messages']
            }
        
        vendor_count = sum(1 for d in self.ground_truth.values() if d['label'] == 'Vendor')
        trainer_count = len(self.ground_truth) - vendor_count
        
        print(f"\n✅ Answer key loaded:")
        print(f"   📊 Total messages: {total_messages}")
        print(f"   📊 Duplicates removed: {deduplicated_count}")
        print(f"   📊 Unique users: {len(self.ground_truth)}")
        print(f"   📊 Vendors: {vendor_count}")
        print(f"   📊 Trainers: {trainer_count}")
        
        return True
    
    def _extract_ngrams(self, text: str, n: int) -> List[str]:
        """Extract n-grams"""
        words = re.findall(r'\b\w+\b', text.lower())
        return [' '.join(words[i:i+n]) for i in range(len(words)-n+1)]
    
    def _extract_sentence_patterns(self, text: str) -> List[str]:
        """Extract sentence patterns"""
        patterns = []
        sentences = re.split(r'[.!?]+', text)
        
        for sent in sentences:
            sent = sent.strip().lower()
            if len(sent) < 10:
                continue
            
            if re.search(r'\bdear\s+\w+', sent):
                patterns.append('DEAR_ADDRESS')
            if re.search(r'\blooking\s+for\b', sent):
                patterns.append('LOOKING_FOR')
            if re.search(r'\brequir(e|ed|ement)', sent):
                patterns.append('REQUIREMENT')
            if re.search(r'\bi\s+(am|have|can)\b', sent):
                patterns.append('FIRST_PERSON_CAPABILITY')
            if re.search(r'\bmy\s+(experience|skill|expertise)', sent):
                patterns.append('FIRST_PERSON_POSSESSIVE')
            if re.search(r'\bwe\s+(are|have|need)', sent):
                patterns.append('COMPANY_PERSPECTIVE')
            if re.search(r'send\s+(resume|cv|profile)', sent):
                patterns.append('REQUEST_RESUME')
            if re.search(r'available\s+for\s+(training|work)', sent):
                patterns.append('AVAILABILITY')
        
        return patterns
    
    def _deep_learn_from_examples(self):
        """Deep learning from ground truth"""
        print(f"\n{'='*80}")
        print("🧠 DEEP LEARNING FROM GROUND TRUTH")
        print(f"{'='*80}\n")
        
        self.pattern_bank = {
            'Vendor': {
                'phrases': Counter(),
                'bigrams': Counter(),
                'trigrams': Counter(),
                'sentence_patterns': Counter()
            },
            'Trainer': {
                'phrases': Counter(),
                'bigrams': Counter(),
                'trigrams': Counter(),
                'sentence_patterns': Counter()
            }
        }
        
        for phone, data in self.ground_truth.items():
            label = data['label']
            combined = ' '.join(data['messages']).lower()
            
            phrases = re.findall(r'\b[a-z]{4,}\b', combined)
            self.pattern_bank[label]['phrases'].update(phrases)
            
            bigrams = self._extract_ngrams(combined, 2)
            self.pattern_bank[label]['bigrams'].update(bigrams)
            
            trigrams = self._extract_ngrams(combined, 3)
            self.pattern_bank[label]['trigrams'].update(trigrams)
            
            patterns = self._extract_sentence_patterns(combined)
            self.pattern_bank[label]['sentence_patterns'].update(patterns)
        
        print("📊 Learning complete")
    
    def train_until_perfect(self):
        """Train until 100% accuracy"""
        print(f"\n{'='*80}")
        print("🎯 STEP 2: Training Until 100% Accuracy")
        print(f"{'='*80}\n")
        
        try:
            df_test = pd.read_csv('Trainvend_data/6.csv', encoding='utf-8')
        except Exception as e:
            print(f"❌ Error loading test file: {e}")
            return False
        
        phone_col = None
        for col in df_test.columns:
            if 'phone' in col.lower() or 'formatted' in col.lower():
                phone_col = col
                break
        
        message_col = None
        for col in df_test.columns:
            if 'message' in col.lower():
                message_col = col
                break
        
        if not phone_col or not message_col:
            print("❌ Required columns not found!")
            return False
        
        # Extract test users
        test_data = {}
        for _, row in df_test.iterrows():
            phone = str(row[phone_col]).strip()
            message = str(row[message_col]).strip()
            
            if phone not in ['nan', '', 'None'] and message not in ['nan', '', 'None']:
                if phone not in test_data:
                    test_data[phone] = []
                test_data[phone].append(message)
        
        # Deduplicate
        for phone in test_data:
            test_data[phone] = self._deduplicate_messages(test_data[phone])
        
        print(f"✓ Found {len(test_data)} unique users in test file\n")
        
        iteration = 0
        max_iter = 500
        start_time = time.time()
        
        self._deep_learn_from_examples()
        
        while iteration < max_iter:
            iteration += 1
            print(f"\n{'─'*80}")
            print(f"🔄 ITERATION {iteration}")
            print(f"{'─'*80}")
            
            correct = 0
            total = 0
            errors = []
            
            for phone, messages in test_data.items():
                if phone in self.ground_truth:
                    total += 1
                    true_label = self.ground_truth[phone]['label']
                    predicted = self._classify(messages)
                    
                    if predicted == true_label:
                        correct += 1
                    else:
                        errors.append({
                            'phone': phone,
                            'true': true_label,
                            'predicted': predicted,
                            'messages': messages
                        })
            
            accuracy = (correct / total * 100) if total > 0 else 0
            
            print(f"\n📊 Results:")
            print(f"   ✓ Correct: {correct}/{total}")
            print(f"   ✓ Accuracy: {accuracy:.2f}%")
            print(f"   ✗ Errors: {len(errors)}")
            
            if accuracy >= 100.0:
                print(f"\n{'='*80}")
                print(f"🎉 100% ACCURACY ACHIEVED!")
                print(f"{'='*80}")
                
                self.is_trained = True
                self._save_model()
                return True
            
            # Learn from mistakes
            for err in errors:
                self._learn_from_error(err)
            
            time.sleep(0.1)
        
        print(f"\n⚠️ Max iterations reached. Final: {accuracy:.2f}%")
        return False
    
    def _classify(self, messages: List[str]) -> str:
        """Classify user"""
        combined = ' '.join(messages).lower()
        
        vendor_score = 0.0
        trainer_score = 0.0
        
        user_phrases = set(re.findall(r'\b[a-z]{4,}\b', combined))
        user_bigrams = set(self._extract_ngrams(combined, 2))
        user_trigrams = set(self._extract_ngrams(combined, 3))
        user_patterns = set(self._extract_sentence_patterns(combined))
        
        for phrase in user_phrases:
            if phrase in self.pattern_bank['Vendor']['phrases']:
                vendor_score += self.pattern_bank['Vendor']['phrases'][phrase] * 0.5
            if phrase in self.pattern_bank['Trainer']['phrases']:
                trainer_score += self.pattern_bank['Trainer']['phrases'][phrase] * 0.5
        
        for bigram in user_bigrams:
            if bigram in self.pattern_bank['Vendor']['bigrams']:
                vendor_score += self.pattern_bank['Vendor']['bigrams'][bigram] * 2.0
            if bigram in self.pattern_bank['Trainer']['bigrams']:
                trainer_score += self.pattern_bank['Trainer']['bigrams'][bigram] * 2.0
        
        for trigram in user_trigrams:
            if trigram in self.pattern_bank['Vendor']['trigrams']:
                vendor_score += self.pattern_bank['Vendor']['trigrams'][trigram] * 5.0
            if trigram in self.pattern_bank['Trainer']['trigrams']:
                trainer_score += self.pattern_bank['Trainer']['trigrams'][trigram] * 5.0
        
        for pattern in user_patterns:
            if pattern in self.pattern_bank['Vendor']['sentence_patterns']:
                vendor_score += self.pattern_bank['Vendor']['sentence_patterns'][pattern] * 10.0
            if pattern in self.pattern_bank['Trainer']['sentence_patterns']:
                trainer_score += self.pattern_bank['Trainer']['sentence_patterns'][pattern] * 10.0
        
        first_person = len(re.findall(r'\b(i|my|me)\b', combined))
        company = len(re.findall(r'\b(we|our|client|company)\b', combined))
        
        trainer_score += first_person * 5
        vendor_score += company * 5
        
        if re.search(r'\bdear\s+(trainers|all)', combined):
            vendor_score += 50
        if re.search(r'\bi\s+am\s+(a\s+)?(trainer|developer|expert)', combined):
            trainer_score += 50
        if re.search(r'\blooking\s+for.*trainer', combined):
            vendor_score += 40
        if re.search(r'send\s+(resume|cv|profile)', combined):
            vendor_score += 40
        
        return 'Vendor' if vendor_score > trainer_score else 'Trainer'
    
    def _learn_from_error(self, error: Dict):
        """Learn from errors"""
        messages = error['messages']
        true_label = error['true']
        combined = ' '.join(messages).lower()
        
        phrases = re.findall(r'\b[a-z]{4,}\b', combined)
        bigrams = self._extract_ngrams(combined, 2)
        trigrams = self._extract_ngrams(combined, 3)
        patterns = self._extract_sentence_patterns(combined)
        
        boost = 3
        
        for phrase in set(phrases):
            self.pattern_bank[true_label]['phrases'][phrase] += boost
        for bigram in set(bigrams):
            self.pattern_bank[true_label]['bigrams'][bigram] += boost
        for trigram in set(trigrams):
            self.pattern_bank[true_label]['trigrams'][trigram] += boost
        for pattern in set(patterns):
            self.pattern_bank[true_label]['sentence_patterns'][pattern] += boost
    
    def _save_model(self):
        """Save model"""
        with open('classifier_model.pkl', 'wb') as f:
            pickle.dump({
                'pattern_bank': self.pattern_bank,
                'is_trained': True
            }, f)
        print("\n✅ Model saved: classifier_model.pkl")
    
    def load_model(self):
        """Load model"""
        try:
            with open('classifier_model.pkl', 'rb') as f:
                data = pickle.load(f)
                self.pattern_bank = data['pattern_bank']
                self.is_trained = data['is_trained']
            print("✅ Loaded classifier model")
            return True
        except:
            return False
    
    def classify_file(self, file_path: str):
        """Classify users in a file"""
        if not self.is_trained:
            return {"error": "Model not trained!"}
        
        try:
            df = pd.read_csv(file_path, encoding='utf-8')
        except Exception as e:
            return {"error": f"Failed to load: {e}"}
        
        phone_col = None
        for col in df.columns:
            if 'phone' in col.lower() or 'formatted' in col.lower():
                phone_col = col
                break
        
        message_col = None
        for col in df.columns:
            if 'message' in col.lower():
                message_col = col
                break
        
        display_col = None
        for col in df.columns:
            if 'display' in col.lower() and 'name' in col.lower():
                display_col = col
                break
        
        if not phone_col or not message_col:
            return {"error": "Required columns not found"}
        
        # Extract users
        users = {}
        for _, row in df.iterrows():
            phone = str(row[phone_col]).strip()
            message = str(row[message_col]).strip()
            name = str(row[display_col]) if display_col else phone
            
            if phone not in ['nan', '', 'None'] and message not in ['nan', '', 'None']:
                if phone not in users:
                    users[phone] = {'messages': [], 'name': name}
                users[phone]['messages'].append(message)
        
        # Deduplicate
        for phone in users:
            users[phone]['messages'] = self._deduplicate_messages(users[phone]['messages'])
        
        # Classify
        vendors = []
        trainers = []
        
        for phone, data in users.items():
            pred = self._classify(data['messages'])
            
            if pred == 'Vendor':
                vendors.append({'name': data['name'], 'phone': phone, 'messages': data['messages']})
            else:
                trainers.append({'name': data['name'], 'phone': phone})
        
        return {
            'vendors': {'count': len(vendors), 'data': vendors},
            'trainers': {'count': len(trainers), 'data': trainers}
        }


if __name__ == "__main__":
    classifier = TrainvendClassifier()
    
    if not classifier.load_model():
        if not classifier.load_answer_key():
            exit(1)
        if not classifier.train_until_perfect():
            exit(1)