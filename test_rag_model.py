import os
from rag_model import RAGModel

if __name__ == "__main__":
    # Verify model exists
    if not os.path.exists("saved_rag_model"):
        print("Error: Saved model not found. Please run rag_model.py first to train and save the model.")
        exit(1)
    
    # Load saved model
    print("Loading saved RAG model...")
    rag_model = RAGModel(model_dir="saved_rag_model")
    
    # Generate professional assessment report
    print("\nGenerating assessment report...")
    report = rag_model.generate_assessment_report(
        resume_path="samples/sample_resume.txt",
        job_description_path="samples/sample_job_description.txt",
        job_type="technical"
    )
    
    print("\n" + "="*80)
    print(report)
    print("="*80)
    print("\nAssessment report generated successfully!")