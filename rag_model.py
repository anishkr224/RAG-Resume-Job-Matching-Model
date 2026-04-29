import os
import re
import json
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import spacy
from spacy.matcher import PhraseMatcher
from spacy.util import filter_spans
import PyPDF2
import docx
import warnings
import faiss
import joblib
warnings.filterwarnings('ignore')

class RAGModel:
    def __init__(self, skill_embeddings_path=None, tntbu_data_path=None, model_dir=None):
        if model_dir:
            self.load(model_dir)
            return
            
        # Initialize powerful transformer-based NLP components
        self.nlp = spacy.load("en_core_web_trf")
        self.model = SentenceTransformer("all-mpnet-base-v2")
        
        # Load skill data
        self.cleaned_skill_data = pd.read_csv("cleaned/cleaned_skill2vec.csv")
        self.original_skills = self.cleaned_skill_data['skill'].tolist()
        
        # Create skill normalization map
        self.skill_normalization_map = {}
        for orig in self.original_skills:
            self.skill_normalization_map[orig.lower()] = orig
            
        # Set up stop words and valid single letters
        self.stop_words = set(spacy.lang.en.stop_words.STOP_WORDS)
        self.stop_words.update(['immediate', 'preferred', 'etc', 'experience', 'working', 'strong', 'ability', 'knowledge',
                                'understanding', 'services', 'development', 'systems', 'engineering', 'field', 'including', 'various', 'using',
                                'based', 'required', 'requirements', 'qualifications', 'skills', 'role', 'position', 'candidate', 'new', 'make',
                                'take', 'give', 'proven', 'excellent', 'solid', 'familiarity', 'expertise', 'proficiency', 'capabilities',
                                'tools', 'technologies', 'platforms', 'frameworks', 'languages'])
        self.valid_single_letters = {'c', 'r', 'c++'}
        
        # Load and index skill embeddings with FAISS
        skill_embeddings_df = pd.read_csv(skill_embeddings_path)
        embeddings_array = np.ascontiguousarray(
            skill_embeddings_df.values.astype(np.float32)
        )
        self._initialize_faiss_index(embeddings_array)
        
        # Create skill grouping map
        self.skill_grouping_map = self.create_skill_grouping_map()
        
        # Load tntbu dataset
        self.tntbu_df = pd.read_csv(tntbu_data_path)
    
    def _initialize_faiss_index(self, embeddings_array):
        """Initialize FAISS index with given embeddings"""
        dimension = embeddings_array.shape[1]
        
        # Create FAISS index - use inner product for cosine similarity
        self.index = faiss.IndexFlatIP(dimension)
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings_array)
        
        # Add embeddings to index
        self.index.add(embeddings_array)
        print(f"FAISS index created with {self.index.ntotal} skill embeddings")

    def create_skill_grouping_map(self):
        """Create map to group similar skills under canonical names"""
        grouping_map = {}
        skill_variations = {
            'restful apis': ['apis', 'restful', 'restful apis'],
            'ci/cd pipelines': ['ci', 'cd', 'pipelines', 'ci/cd', 'cd pipelines'],
            'cloud services': ['cloud', 'cloud services'],
            'version control': ['git', 'version control', 'control systems'],
            'computer science': ['computer', 'science', 'computer science'],
            'nosql databases': ['mongodb', 'nosql', 'nosql databases'],
            'relational databases': ['mysql', 'postgresql', 'relational databases'],
            'backend development': ['backend', 'backend development'],
            'microservices architecture': ['microservices', 'architecture', 'microservices architecture'],
            'full-stack development': ['full stack', 'stack', 'stack development', 'full-stack'],
            'react.js': ['react', 'reactjs'],
            'node.js': ['node', 'nodejs'],
            'python': ['python programming'],
            'javascript': ['js', 'ecmascript'],
            'docker': ['docker containers'],
            'kubernetes': ['k8s'],
            'aws': ['amazon web services'],
            'azure': ['microsoft azure'],
            'git': ['git version control']
        }
        
        for canonical, variations in skill_variations.items():
            for variation in variations:
                grouping_map[variation.lower()] = canonical
                
        return grouping_map

    def save(self, model_dir):
        """Save the entire model to a directory for future loading"""
        os.makedirs(model_dir, exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, os.path.join(model_dir, "skill_index.faiss"))
        
        # Save data structures
        joblib.dump({
            'skill_normalization_map': self.skill_normalization_map,
            'skill_grouping_map': self.skill_grouping_map,
            'stop_words': self.stop_words,
            'valid_single_letters': self.valid_single_letters,
            'original_skills': self.original_skills
        }, os.path.join(model_dir, "metadata.pkl"))
        
        # Save DataFrames
        self.cleaned_skill_data.to_csv(os.path.join(model_dir, "cleaned_skill_data.csv"), index=False)
        self.tntbu_df.to_csv(os.path.join(model_dir, "tntbu_df.csv"), index=False)
        
        # Save model configuration
        with open(os.path.join(model_dir, "config.json"), 'w') as f:
            json.dump({
                'spacy_model': 'en_core_web_trf',
                'sentence_transformer': 'all-mpnet-base-v2'
            }, f)
        
        print(f"Model saved to {model_dir}")

    def load(self, model_dir):
        """Load a saved model from directory"""
        # Load configuration
        with open(os.path.join(model_dir, "config.json")) as f:
            config = json.load(f)
        
        # Load NLP components
        self.nlp = spacy.load(config['spacy_model'])
        self.model = SentenceTransformer(config['sentence_transformer'])
        
        # Load FAISS index
        self.index = faiss.read_index(os.path.join(model_dir, "skill_index.faiss"))
        
        # Load metadata
        metadata = joblib.load(os.path.join(model_dir, "metadata.pkl"))
        self.skill_normalization_map = metadata['skill_normalization_map']
        self.skill_grouping_map = metadata['skill_grouping_map']
        self.stop_words = metadata['stop_words']
        self.valid_single_letters = metadata['valid_single_letters']
        self.original_skills = metadata['original_skills']
        
        # Load DataFrames
        self.cleaned_skill_data = pd.read_csv(os.path.join(model_dir, "cleaned_skill_data.csv"))
        self.tntbu_df = pd.read_csv(os.path.join(model_dir, "tntbu_df.csv"))
        
        print(f"Model loaded from {model_dir}")

    def create_skill_matcher(self):
        """Create optimized phrase matcher for skills"""
        matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
        patterns = [self.nlp.make_doc(skill) for skill in self.original_skills]
        matcher.add("SKILL", patterns)
        return matcher

    def normalize_skill_name(self, skill):
        """Normalize skill name to canonical form"""
        # Apply grouping first
        lower_skill = skill.lower()
        if lower_skill in self.skill_grouping_map:
            return self.skill_grouping_map[lower_skill]
        
        # Then apply normalization map
        if lower_skill in self.skill_normalization_map:
            return self.skill_normalization_map[lower_skill]
        
        # Return original with capitalization
        return skill.title()

    def extract_skills_with_ner(self, text, is_jd=False):
        """Enhanced skill extraction with three-layer validation"""
        if is_jd:
            text = self.extract_requirements_section(text)
            
        doc = self.nlp(text)
        matcher = self.create_skill_matcher()
        matches = matcher(doc)
        skills_found = set()
        seen_tokens = set()
        
        # Process matcher matches: collect spans and filter overlaps
        spans_objects = []
        for match_id, start, end in matches:
            spans_objects.append(doc[start:end])
        filtered_spans = filter_spans(spans_objects)  # Keeps longest spans
        
        for span in filtered_spans:
            skill_text = span.text.strip()
            skill_lower = skill_text.lower()
            
            # Skip pronouns, determiners, and stop words
            if (span[0].pos_ in ['PRON', 'DET'] or 
                skill_lower in self.stop_words or
                (len(skill_lower) == 1 and skill_lower not in self.valid_single_letters)):
                continue
                
            # Mark tokens as seen
            for token in span:
                seen_tokens.add(token.i)
                
            skills_found.add(skill_text)
        
        # Process noun chunks
        for chunk in doc.noun_chunks:
            # Skip if any token is in seen_tokens
            if any(token.i in seen_tokens for token in chunk):
                continue
                
            chunk_text = chunk.text.strip()
            chunk_lower = chunk_text.lower()
            
            # Filter invalid chunks
            if (len(chunk) < 2 or 
                chunk.root.pos_ != 'NOUN' or
                chunk_lower in self.stop_words or
                any(tok.is_punct for tok in chunk)):
                continue
                
            skills_found.add(chunk_text)
        
        # Semantic validation using FAISS
        valid_skills = set()
        if skills_found:
            # Encode candidate skills
            candidate_embeds = self.model.encode(list(skills_found))
            
            # Convert to float32 and normalize
            candidate_embeds = np.ascontiguousarray(
                candidate_embeds.astype(np.float32)
            )
            faiss.normalize_L2(candidate_embeds)
            
            # Search FAISS index
            D, I = self.index.search(candidate_embeds, 1)
            
            # Validate based on similarity threshold
            for i, skill in enumerate(skills_found):
                # D contains inner products (cosine similarity for normalized vectors)
                if D[i][0] >= 0.7:  # Equivalent to cosine distance < 0.3
                    valid_skill = self.original_skills[I[i][0]]
                    valid_skills.add(self.normalize_skill_name(valid_skill))
        
        return list(valid_skills)

    def extract_requirements_section(self, text):
        """Extract relevant sections from job descriptions"""
        section_keywords = ["requirements", "qualifications", "skills", "must have", "should have",
                          "desired skills", "technical skills", "key qualifications"]
        lines = text.split('\n')
        requirements = []
        capture = False
        min_section_length = 20
        section_header_pattern = re.compile(r'^\s*[a-z\s]+:\s*$', re.IGNORECASE)
        
        for line in lines:
            line_stripped = line.strip()
            line_lower = line_stripped.lower()
            
            # Check section headers
            if any(keyword in line_lower for keyword in section_keywords):
                if requirements:  # If we already have content, return it
                    return "\n".join(requirements)
                capture = True
                continue
            
            # Stop at next major section
            if capture and section_header_pattern.match(line_stripped):
                if len("\n".join(requirements)) > min_section_length:
                    return "\n".join(requirements)
                requirements = []
            
            if capture and line_stripped:
                requirements.append(line_stripped)
        
        return "\n".join(requirements) if requirements else text

    def _apply_weights(self, job_type, skill_score, work_experience_score):
        weights = {
            "non-technical": (0.3, 0.7),
            "technical": (0.7, 0.3),
            "both": (0.5, 0.5),
            "unknown": self._get_unknown_weights()
        }
        skill_weight, exp_weight = weights[job_type]
        return (skill_weight * skill_score) + (exp_weight * work_experience_score)

    def _get_unknown_weights(self):
        return (self.tntbu_df['skill_weight'].mean(), 
                self.tntbu_df['experience_weight'].mean())

    @staticmethod
    def extract_text_from_file(file_path):
        """Extract text from various file formats including JSON"""
        if file_path.endswith('.json'):
            with open(file_path, 'r') as f:
                data = json.load(f)
                return "\n".join(data.values()), data
        elif file_path.endswith('.pdf'):
            with open(file_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                text = "\n".join([page.extract_text() for page in reader.pages])
                return text, None
        elif file_path.endswith('.docx'):
            doc = docx.Document(file_path)
            text = "\n".join([para.text for para in doc.paragraphs])
            return text, None
        elif file_path.endswith('.txt'):
            with open(file_path, 'r') as file:
                text = file.read()
                return text, None
        else:
            raise ValueError("Unsupported file format. Use .pdf, .docx, .txt, or .json")

    def extract_structured_info(self, sections):
        """Extract skills and work experience from structured sections"""
        skills = []
        if "Skills" in sections:
            skills_text = sections["Skills"]
            for line in skills_text.split('\n'):
                if ':' in line:
                    category, skill_list = line.split(':', 1)
                    skills.extend([skill.strip() for skill in re.split(r',|;', skill_list)])
        
        # Extract work experience
        work_experience = sections.get("Work Experience", "")
        projects = sections.get("Projects", "")
        education = sections.get("Education", "")
        
        return skills, work_experience + "\n" + projects + "\n" + education

    def calculate_similarity(self, text1, text2):
        """Calculate semantic similarity between two text inputs"""
        if not text1.strip() or not text2.strip():
            return 0.0
            
        embeddings = self.model.encode([text1, text2])
        return cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]

    def generate_alignment_score(self, resume_text, resume_sections, job_description_text, job_type):
        """Calculate alignment score between resume and job description"""
        # Extract skills using structured data if available, otherwise use NER
        if resume_sections:
            skills_resume, resume_work_exp = self.extract_structured_info(resume_sections)
            if not skills_resume:
                skills_resume = self.extract_skills_with_ner(resume_text)
            else:
                # Normalize structured skills
                skills_resume = [self.normalize_skill_name(skill) for skill in skills_resume]
        else:
            skills_resume = self.extract_skills_with_ner(resume_text)
            resume_work_exp = resume_text
        
        # Extract skills from job description using enhanced method
        skills_jd = self.extract_skills_with_ner(job_description_text, is_jd=True)
        
        # Calculate skill similarity
        common_skills = set(skills_resume).intersection(set(skills_jd))
        skill_score = len(common_skills) / len(skills_jd) if skills_jd else 0
        
        # Calculate work experience similarity
        work_experience_score = self.calculate_similarity(
            resume_work_exp, 
            job_description_text
        )
        work_experience_score = max(0, min(work_experience_score, 1))  # Clamp between 0-1
        
        # Determine final score with job-specific weights
        final_score = self._apply_weights(job_type, skill_score, work_experience_score)
        
        return {
            "job_type": job_type,
            "final_score": final_score,
            "skill_score": skill_score,
            "work_experience_score": work_experience_score,
            "common_skills": common_skills,
            "missing_skills": set(skills_jd) - common_skills,
            "resume_skills": skills_resume,
            "job_skills": skills_jd,
            "resume_work_experience": resume_work_exp
        }

    def generate_assessment_report(self, resume_path, job_description_path, job_type):
        """Generate professional assessment report"""
        # Extract text from files
        resume_text, resume_sections = self.extract_text_from_file(resume_path)
        jd_text, _ = self.extract_text_from_file(job_description_path)
        
        # Calculate alignment metrics
        results = self.generate_alignment_score(
            resume_text, 
            resume_sections, 
            jd_text, 
            job_type
        )
        
        # Generate professional report
        report = f"Professional Suitability Assessment Report\n{'=' * 50}\n"
        report += f"Job Type: {results['job_type'].title()}\n"
        report += f"Overall Alignment Score: {results['final_score'] * 100:.1f}%\n\n"
        
        report += "Key Metrics:\n"
        report += f"- Skills Match: {results['skill_score'] * 100:.1f}% "
        report += f"({len(results['common_skills'])}/{len(results['job_skills'])} required skills)\n"
        report += f"- Work Experience Relevance: {results['work_experience_score'] * 100:.1f}%\n\n"
        
        report += "Matching Skills:\n"
        report += "\n".join([f"- {skill}" for skill in sorted(results['common_skills'])]) + "\n\n"
        
        report += "Missing Skills:\n"
        report += "\n".join([f"- {skill}" for skill in sorted(results['missing_skills'])]) + "\n\n"
        
        # Generate recommendation based on score
        if results['final_score'] >= 0.75:
            recommendation = "STRONG RECOMMENDATION: Candidate exhibits excellent alignment with job requirements"
            action = "Proceed to interview stage"
        elif results['final_score'] >= 0.5:
            recommendation = "MODERATE RECOMMENDATION: Candidate shows good potential but has some gaps"
            action = "Consider for interview after addressing key missing skills"
        else:
            recommendation = "LIMITED RECOMMENDATION: Significant skill/experience gaps exist"
            action = "Consider alternative candidates or upskilling opportunities"
            
        report += "Assessment Summary:\n"
        report += f"{recommendation}. {action}.\n\n"
        
        # Add skill gap analysis
        report += "Skill Gap Analysis:\n"
        if results['missing_skills']:
            report += "Candidate is missing these key skills:\n"
            for skill in sorted(results['missing_skills']):
                report += f"- {skill}\n"
        else:
            report += "Candidate has all required technical skills.\n"
            
        # Add development recommendations
        report += "\nDevelopment Recommendations:\n"
        if results['missing_skills']:
            report += "1. Focus on developing these missing skills:\n"
            for i, skill in enumerate(sorted(results['missing_skills'])[:5], 1):
                report += f"   {i}. {skill}\n"
            report += "2. Highlight transferable skills in current experience\n"
            report += "3. Consider targeted training or certifications\n"
        else:
            report += "Candidate has strong technical qualifications. Focus on:\n"
            report += "1. Highlighting leadership experience\n"
            report += "2. Demonstrating problem-solving abilities\n"
            report += "3. Showcasing relevant project accomplishments\n"
        
        report += "\nTechnical Details:\n"
        report += f"- Powered by spaCy en_core_web_trf transformer model\n"
        report += f"- Skills matching combines structured extraction and semantic validation\n"
        report += f"- Semantic similarity using all-mpnet-base-v2 sentence transformer\n"
        report += f"- Skill validation threshold: cosine similarity >= 0.7\n"
        report += f"- Vector search: FAISS for scalable similarity matching\n"
        report += f"- Skill normalization: {len(self.skill_grouping_map)} skill groups consolidated"
        
        return report

if __name__ == "__main__":
    # Train and save the model
    print("Training and saving RAG model...")
    rag_model = RAGModel(
        skill_embeddings_path="embeddings/skill_embeddings.csv",
        tntbu_data_path="weights/cleaned_tntbu_with_weights.csv"
    )
    rag_model.save("saved_rag_model")
    print("Model training and saving completed successfully!")