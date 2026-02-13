import pandas as pd
import re
from collections import Counter, defaultdict
from typing import List, Dict, Set
import hashlib
import warnings
warnings.filterwarnings('ignore')

class SkillExtractor:
    
    def __init__(self):
        print("🔍 Ultra-Strict Skill Extractor Starting...")
        
        # WHITELIST: Only these are valid skills (strict list)
        self.valid_skills = {
            # Programming Languages
            'python', 'java', 'javascript', 'typescript', 'c++', 'c#', 'c', 'go', 'rust',
            'ruby', 'php', 'swift', 'kotlin', 'scala', 'r', 'matlab', 'dart', 'perl',
            'objective-c', 'shell', 'bash', 'powershell', 'vba',
            
            # Web Frontend
            'react', 'angular', 'vue', 'html', 'css', 'sass', 'less', 'jquery',
            'bootstrap', 'tailwind', 'webpack', 'next.js', 'gatsby', 'svelte',
            
            # Web Backend
            'node.js', 'nodejs', 'express', 'django', 'flask', 'fastapi', 'spring',
            'spring boot', 'asp.net', '.net', 'laravel', 'symfony', 'rails',
            
            # Mobile
            'android', 'ios', 'flutter', 'react native', 'xamarin', 'ionic',
            
            # Cloud Platforms
            'aws', 'azure', 'gcp', 'google cloud', 'cloud', 'heroku', 'digitalocean',
            
            # DevOps & Infrastructure
            'docker', 'kubernetes', 'jenkins', 'gitlab', 'github', 'terraform',
            'ansible', 'chef', 'puppet', 'ci/cd', 'devops', 'microservices',
            
            # Databases
            'sql', 'mysql', 'postgresql', 'mongodb', 'redis', 'cassandra',
            'oracle', 'sql server', 'mariadb', 'sqlite', 'dynamodb', 'elasticsearch',
            'neo4j', 'firebase', 'supabase',
            
            # Data & AI
            'data science', 'machine learning', 'deep learning', 'ai', 'nlp',
            'computer vision', 'tensorflow', 'pytorch', 'keras', 'scikit-learn',
            'pandas', 'numpy', 'scipy', 'spark', 'hadoop', 'kafka', 'airflow',
            'tableau', 'power bi', 'looker', 'etl', 'data engineering', 'mlops',
            'snowflake', 'databricks', 'big data',
            
            # Security
            'cyber security', 'cybersecurity', 'ethical hacking', 'penetration testing',
            'network security', 'information security', 'security', 'soc', 'siem',
            
            # Blockchain
            'blockchain', 'ethereum', 'solidity', 'web3', 'smart contracts',
            
            # APIs & Integration
            'rest', 'restful', 'api', 'graphql', 'soap', 'grpc',
            
            # OS & Tools
            'linux', 'unix', 'windows', 'git', 'svn', 'jira', 'confluence',
            
            # Testing
            'selenium', 'cypress', 'jest', 'junit', 'pytest', 'testing', 'qa',
            'automation', 'tdd', 'bdd',
            
            # Enterprise
            'salesforce', 'sap', 'oracle', 'sharepoint', 'servicenow', 'workday',
            
            # Other
            'dsa', 'data structures', 'algorithms', 'full stack', 'frontend',
            'backend', 'ui/ux', 'ux/ui', 'agile', 'scrum', 'kanban'
        }
        
        # Skill normalization (merge variations)
        self.skill_normalization = {
            # Cloud
            'gcp': 'Cloud (GCP)',
            'google cloud': 'Cloud (GCP)',
            'google cloud platform': 'Cloud (GCP)',
            'cloud gcp': 'Cloud (GCP)',
            'cloud (gcp)': 'Cloud (GCP)',
            
            'aws': 'Cloud (AWS)',
            'amazon web services': 'Cloud (AWS)',
            'cloud aws': 'Cloud (AWS)',
            'cloud (aws)': 'Cloud (AWS)',
            
            'azure': 'Cloud (Azure)',
            'microsoft azure': 'Cloud (Azure)',
            'cloud azure': 'Cloud (Azure)',
            'cloud (azure)': 'Cloud (Azure)',
            
            # Python
            'python': 'Python',
            'python programming': 'Python',
            'python dsa': 'Python (DSA)',
            'python data structures': 'Python (DSA)',
            
            # Java
            'java': 'Java',
            'java programming': 'Java',
            'java full stack': 'Java Full Stack',
            'full stack java': 'Java Full Stack',
            
            # JavaScript
            'javascript': 'JavaScript',
            'js': 'JavaScript',
            
            # Data Science
            'data science': 'Data Science',
            'data scientist': 'Data Science',
            
            # Machine Learning
            'machine learning': 'Machine Learning',
            'ml': 'Machine Learning',
            
            # AI
            'ai': 'Artificial Intelligence',
            'artificial intelligence': 'Artificial Intelligence',
            
            # Cyber Security
            'cyber security': 'Cyber Security',
            'cybersecurity': 'Cyber Security',
            'cyber security (cism)': 'Cyber Security (CISM)',
            'information security': 'Cyber Security',
            
            # Full Stack
            'full stack': 'Full Stack',
            'fullstack': 'Full Stack',
            
            # DevOps
            'devops': 'DevOps',
            'dev ops': 'DevOps',
            
            # React
            'react': 'React',
            'reactjs': 'React',
            'react.js': 'React',
            
            # Node
            'node': 'Node.js',
            'nodejs': 'Node.js',
            'node.js': 'Node.js',
            
            # .NET
            '.net': '.NET',
            'dotnet': '.NET',
            'asp.net': 'ASP.NET',
            
            # SQL
            'sql': 'SQL',
            'mysql': 'MySQL',
            'postgresql': 'PostgreSQL',
        }
    
    def _is_valid_tech_skill(self, skill: str) -> bool:
        """
        ULTRA STRICT: Only return True if skill is in our whitelist
        """
        skill_lower = skill.lower().strip()
        
        # Must be in our valid skills list
        if skill_lower in self.valid_skills:
            return True
        
        # Check for partial matches with compound skills
        for valid in self.valid_skills:
            if valid in skill_lower and len(valid) > 3:
                # e.g., "Python (DSA)" contains "python"
                return True
        
        # Check for specific patterns that are always valid
        # Cloud variations
        if re.search(r'\bcloud\s*\((?:gcp|aws|azure)\)', skill_lower):
            return True
        
        # Programming with additions like "Python DSA", "Java Full Stack"
        if re.search(r'\b(python|java|javascript)\s+(dsa|full\s*stack|programming)', skill_lower):
            return True
        
        # Cyber Security with certs
        if re.search(r'cyber\s*security\s*\((?:cism|cissp|ceh)\)', skill_lower):
            return True
        
        return False
    
    def _normalize_skill(self, skill: str) -> str:
        """Normalize to canonical form"""
        skill_lower = skill.lower().strip()
        
        # Direct match
        if skill_lower in self.skill_normalization:
            return self.skill_normalization[skill_lower]
        
        # Cloud special handling
        if 'gcp' in skill_lower or 'google cloud' in skill_lower:
            return 'Cloud (GCP)'
        if 'aws' in skill_lower and 'amazon' not in skill_lower:
            return 'Cloud (AWS)'
        if 'azure' in skill_lower:
            return 'Cloud (Azure)'
        
        # Return title case
        return skill.strip().title()
    
    def _clean_skill(self, skill: str) -> str:
        """Clean skill text"""
        # Remove common non-skill words
        skill = re.sub(r'\s+(trainer|developer|expert|instructor|engineer|professional)s?$', '', skill, flags=re.IGNORECASE)
        skill = re.sub(r'\s+(in|for|with|and|or|the|a|an|required|needed|wanted)$', '', skill, flags=re.IGNORECASE)
        skill = re.sub(r'^(the|a|an|urgent|immediate)\s+', '', skill, flags=re.IGNORECASE)
        
        # Remove extra whitespace
        skill = ' '.join(skill.split())
        
        return skill.strip()
    
    def _extract_skills_from_message(self, message: str) -> Set[str]:
        """
        Extract ONLY valid technical skills from message
        Strategy: Be extremely conservative, reject by default
        """
        skills = set()
        
        # Pattern 1: "Trainer Requirement - SKILL" or "Trainer Requirement : SKILL"
        pattern1 = r'(?:Trainer|Training)\s+Requirement\s*[-–—:]\s*([^\n📍🔥]+?)(?=[\n📍🔥]|Location|Duration|$)'
        for match in re.finditer(pattern1, message, re.IGNORECASE):
            raw_skill = match.group(1).strip()
            
            # Clean and validate
            cleaned = self._clean_skill(raw_skill)
            
            # Split if contains multiple skills (e.g., "Python and Java")
            parts = re.split(r'\s+(?:and|or|,)\s+', cleaned, flags=re.IGNORECASE)
            
            for part in parts:
                part = part.strip()
                if len(part) > 1 and self._is_valid_tech_skill(part):
                    normalized = self._normalize_skill(part)
                    skills.add(normalized)
        
        # Pattern 2: "looking for SKILL trainer"
        pattern2 = r'looking\s+for\s+(?:an?\s+)?([A-Z][A-Za-z0-9\s\(\)\/\-\+\.#]+?)\s+(?:trainer|developer|expert|instructor|professional)'
        for match in re.finditer(pattern2, message, re.IGNORECASE):
            raw_skill = match.group(1).strip()
            cleaned = self._clean_skill(raw_skill)
            
            if self._is_valid_tech_skill(cleaned):
                normalized = self._normalize_skill(cleaned)
                skills.add(normalized)
        
        # Pattern 3: "SKILL trainer required/needed"
        pattern3 = r'\b([A-Z][A-Za-z0-9\s\(\)\/\-\+\.#]{2,40}?)\s+(?:trainer|developer|expert|instructor)\s+(?:required|needed|wanted|urgent)'
        for match in re.finditer(pattern3, message):
            raw_skill = match.group(1).strip()
            cleaned = self._clean_skill(raw_skill)
            
            if self._is_valid_tech_skill(cleaned):
                normalized = self._normalize_skill(cleaned)
                skills.add(normalized)
        
        # Pattern 4: Explicit tech keywords with context
        explicit_tech = [
            r'\b(Cloud\s*\((?:GCP|AWS|Azure)\))',
            r'\b(Google\s+Cloud(?:\s+Platform)?)',
            r'\b(GCP)',
            r'\b(AWS)',
            r'\b(Azure)',
            r'\b(Python(?:\s+(?:DSA|Programming|Full\s+Stack))?)',
            r'\b(Java(?:\s+Full\s+Stack)?)',
            r'\b(Machine\s+Learning)',
            r'\b(Data\s+Science)',
            r'\b(Artificial\s+Intelligence)',
            r'\b(Cyber\s+Security(?:\s*\([^)]+\))?)',
            r'\b(Full\s+Stack)',
            r'\b(React(?:\s+(?:JS|Native))?)',
            r'\b(Angular)',
            r'\b(DevOps)',
            r'\b(Node\.?js)',
            r'\b(\.NET)',
            r'\b(C\+\+)',
            r'\b(C#)',
            r'\b(JavaScript)',
            r'\b(TypeScript)',
            r'\b(Salesforce)',
            r'\b(SAP)',
            r'\b(Tableau)',
            r'\b(Power\s+BI)',
        ]
        
        for pattern in explicit_tech:
            for match in re.finditer(pattern, message, re.IGNORECASE):
                skill = match.group(1).strip()
                
                # Check context (must be near training-related words)
                context_start = max(0, match.start() - 80)
                context_end = min(len(message), match.end() + 80)
                context = message[context_start:context_end].lower()
                
                training_keywords = ['trainer', 'training', 'requirement', 'looking', 'need', 'wanted', 'developer', 'expert']
                
                if any(kw in context for kw in training_keywords):
                    cleaned = self._clean_skill(skill)
                    if self._is_valid_tech_skill(cleaned):
                        normalized = self._normalize_skill(cleaned)
                        skills.add(normalized)
        
        return skills
    
    def extract_skills_from_vendors(self, vendor_data: List[Dict], progress_callback=None) -> Counter:
        """
        Extract skills with ULTRA-STRICT validation
        Count: Each skill ONCE per vendor
        """
        
        skill_to_vendors = defaultdict(set)
        
        total = len(vendor_data)
        print(f"\n🔍 Extracting skills from {total} vendors (ULTRA-STRICT mode)...")
        
        for idx, vendor in enumerate(vendor_data):
            phone = vendor.get('phone', f'vendor_{idx}')
            messages = vendor.get('messages', [])
            
            # Deduplicate messages
            unique_messages = []
            seen = set()
            for msg in messages:
                msg_hash = hashlib.md5(msg.lower().strip().encode()).hexdigest()
                if msg_hash not in seen:
                    seen.add(msg_hash)
                    unique_messages.append(msg)
            
            # Extract skills
            vendor_skills = set()
            for message in unique_messages:
                message_skills = self._extract_skills_from_message(message)
                vendor_skills.update(message_skills)
            
            # Count each skill once per vendor
            for skill in vendor_skills:
                skill_to_vendors[skill].add(phone)
            
            if (idx + 1) % 20 == 0:
                print(f"   Processed {idx + 1}/{total} vendors...")
        
        # Convert to Counter
        skill_counts = Counter()
        for skill, vendor_set in skill_to_vendors.items():
            skill_counts[skill] = len(vendor_set)
        
        print(f"\n✅ Extraction complete:")
        print(f"   Valid technical skills: {len(skill_counts)}")
        print(f"   Total vendors analyzed: {total}")
        
        # Show top 15 skills
        print(f"\n📊 Top 15 skills in demand:")
        for skill, count in skill_counts.most_common(15):
            print(f"   {skill}: {count} vendors")
        
        return skill_counts


if __name__ == "__main__":
    extractor = SkillExtractor()
    print("✅ Ultra-Strict Skill Extractor Ready")
