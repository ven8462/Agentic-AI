"""
Interactive CLI for Job Application RAG System
Run this for a user-friendly command-line interface
"""

import os
import sys
from job_rag_system import JobRAGSystem

def print_header(text):
    """Print a formatted header"""
    print("\n" + "="*60)
    print(text.center(60))
    print("="*60)

def print_section(text):
    """Print a section divider"""
    print("\n" + "-"*60)
    print(text)
    print("-"*60)

def get_user_input(prompt, default=None):
    """Get user input with optional default"""
    if default:
        response = input(f"{prompt} [{default}]: ").strip()
        return response if response else default
    return input(f"{prompt}: ").strip()

def main():
    print_header("JOB APPLICATION RAG SYSTEM")
    
    # Check for embeddings file
    default_path = "findwork_jobs_embeddings.csv"
    
    if not os.path.exists(default_path):
        print("\n⚠️  Embeddings file not found!")
        embeddings_path = get_user_input(
            "Enter path to your embeddings CSV file",
            default_path
        )
        
        if not os.path.exists(embeddings_path):
            print(f"\n❌ File not found: {embeddings_path}")
            print("Please make sure your embeddings file exists.")
            return
    else:
        embeddings_path = default_path
    
    # Initialize system
    print("\n🔧 Initializing RAG system...")
    try:
        rag = JobRAGSystem(embeddings_path)
        print("✅ System initialized successfully!")
    except Exception as e:
        print(f"❌ Error initializing system: {e}")
        return
    
    # Show statistics
    print_section("DATASET STATISTICS")
    print(f"Total chunks: {len(rag.df)}")
    print(f"Unique jobs: {rag.df['job_id'].nunique()}")
    print(f"Companies: {rag.df['company_name'].nunique()}")
    
    # Show some company examples
    top_companies = rag.df['company_name'].value_counts().head(10)
    print("\nTop companies in dataset:")
    for company, count in top_companies.items():
        print(f"  • {company}: {count} job(s)")
    
    # Main interaction loop
    while True:
        print_header("MAIN MENU")
        print("\nWhat would you like to do?")
        print("1. Search for jobs by company name")
        print("2. Browse all companies")
        print("3. View application history")
        print("4. Update user profile")
        print("5. Exit")
        
        choice = get_user_input("\nEnter your choice (1-5)")
        
        if choice == "1":
            # Search by company
            company_name = get_user_input("\nEnter company name to search")
            
            if not company_name:
                print("❌ Company name cannot be empty")
                continue
            
            job_list = rag.interactive_apply(company_name)
            
            if not job_list or len(job_list) == 0:
                continue
            
            # Let user select a job
            while True:
                selection = get_user_input(
                    f"\nSelect a position (1-{len(job_list)}) or 'b' to go back"
                )
                
                if selection.lower() == 'b':
                    break
                
                try:
                    idx = int(selection) - 1
                    if 0 <= idx < len(job_list):
                        selected_job_id = job_list[idx]
                        
                        # Confirm application
                        confirm = get_user_input(
                            "\nGenerate cover letter for this position? (y/n)",
                            "y"
                        )
                        
                        if confirm.lower() == 'y':
                            rag.apply_to_job(selected_job_id)
                            
                            # Ask if they want to apply to another
                            another = get_user_input(
                                "\nApply to another position? (y/n)",
                                "n"
                            )
                            if another.lower() != 'y':
                                break
                        else:
                            break
                    else:
                        print(f"❌ Please enter a number between 1 and {len(job_list)}")
                except ValueError:
                    print("❌ Invalid input. Please enter a number.")
        
        elif choice == "2":
            # Browse companies
            print_section("AVAILABLE COMPANIES")
            companies = sorted(rag.df['company_name'].unique())
            
            print(f"\nFound {len(companies)} companies:")
            for i, company in enumerate(companies, 1):
                job_count = len(rag.df[rag.df['company_name'] == company]['job_id'].unique())
                print(f"{i:3d}. {company} ({job_count} job(s))")
                
                if i % 20 == 0 and i < len(companies):
                    more = get_user_input("\nShow more? (y/n)", "y")
                    if more.lower() != 'y':
                        break
            
            # Let them select a company
            company_input = get_user_input(
                "\nEnter company name or number to view jobs (or press Enter to go back)"
            )
            
            if company_input:
                try:
                    # Try to parse as number
                    idx = int(company_input) - 1
                    if 0 <= idx < len(companies):
                        selected_company = companies[idx]
                    else:
                        selected_company = company_input
                except ValueError:
                    selected_company = company_input
                
                job_list = rag.interactive_apply(selected_company)
                
                if job_list and len(job_list) > 0:
                    selection = get_user_input(
                        f"\nSelect a position (1-{len(job_list)}) or press Enter to go back"
                    )
                    
                    if selection:
                        try:
                            idx = int(selection) - 1
                            if 0 <= idx < len(job_list):
                                rag.apply_to_job(job_list[idx])
                        except ValueError:
                            print("❌ Invalid selection")
        
        elif choice == "3":
            # View history
            print_section("APPLICATION HISTORY")
            
            if len(rag.application_history) == 0:
                print("\nNo applications yet.")
            else:
                print(f"\nTotal applications: {len(rag.application_history)}\n")
                for i, app in enumerate(rag.application_history, 1):
                    print(f"{i}. {app['company']} - {app['role']}")
                    print(f"   Generated: {app['timestamp']}")
                    print(f"   File: {app['filepath']}\n")
            
            input("\nPress Enter to continue...")
        
        elif choice == "4":
            print_section("UPDATE USER PROFILE")
            current = rag.memory.get_user_profile() if hasattr(rag, "memory") else {}
            print("\nCurrent profile:")
            for k, v in current.items():
                print(f"  {k}: {v}")

            print("\nEnter new values or leave blank to keep current.")

            name = get_user_input("Name", current.get("name", ""))
            email = get_user_input("Email", current.get("email", ""))
            phone = get_user_input("Phone", current.get("phone", ""))
            linkedin = get_user_input("LinkedIn", current.get("linkedin", ""))
            years = get_user_input("Years of experience", str(current.get("years_experience", 0)))
            title = get_user_input("Current title", current.get("current_title", ""))
            skills_raw = get_user_input("Key skills (comma-separated)", ", ".join(current.get("key_skills", [])))

            try:
                years_int = int(years) if years else current.get("years_experience", 0)
            except ValueError:
                years_int = current.get("years_experience", 0)

            skills = [s.strip() for s in skills_raw.split(",")] if skills_raw else current.get("key_skills", [])

            rag.update_user_profile({
                "name": name,
                "email": email,
                "phone": phone,
                "linkedin": linkedin,
                "years_experience": years_int,
                "current_title": title,
                "key_skills": skills,
            })
            print("\n✅ Profile updated and saved.")
            input("\nPress Enter to continue...")
        
        elif choice == "5":
            # Exit
            print_header("GOODBYE!")
            print("\nYour applications are saved in:")
            print(f"  {rag.config['output_dir']}/\n")
            break
        
        else:
            print("❌ Invalid choice. Please enter 1-5.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Application interrupted. Goodbye!")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        print("\nPlease check your configuration and try again.")