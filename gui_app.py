import sys
import pickle
import pandas as pd
import os
from datetime import datetime
from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QLineEdit, QGroupBox,
    QComboBox, QPushButton, QGridLayout, QMessageBox, QTextEdit,
    QHBoxLayout, QVBoxLayout, QStackedWidget
)
from PyQt5.QtGui import QFont
from PyQt5.QtCore import Qt, QTimer, QObject, QThread, pyqtSignal, pyqtSlot
import sqlite3

# --- Path Constants ---
# BASE_DIR should resolve to the directory where this gui_app.py script is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --- Database Path Logic ---
# Force the database file to be in the same directory as the script.
DB_FILE_PATH = os.path.join(BASE_DIR, "prediction_history.db")

# Add more explicit prints for path verification
print(f"DEBUG: BASE_DIR resolved to: {BASE_DIR}")
print(f"DEBUG: Final DB_FILE_PATH set to: {DB_FILE_PATH}")

LOGISTIC_MODEL_PATH = os.path.join(BASE_DIR, 'logistic_regression_model.pkl')
RF_MODEL_PATH = os.path.join(BASE_DIR, 'random_forest_model.pkl')
SVM_MODEL_PATH = os.path.join(BASE_DIR, 'svm_model.pkl')
STYLES_PATH = os.path.join(BASE_DIR, "styles.qss") # Path to your QSS file


# --- Worker Class ---
class PredictionWorker(QObject):
    prediction_finished = pyqtSignal(dict)

    def __init__(self, pipeline_lr, pipeline_rf, pipeline_svm):
        super().__init__()
        self.pipeline_lr, self.pipeline_rf, self.pipeline_svm = pipeline_lr, pipeline_rf, pipeline_svm

    @pyqtSlot(dict)
    def execute_prediction(self, input_dict_for_prediction):
        try:
            if not all([self.pipeline_lr, self.pipeline_rf, self.pipeline_svm]):
                self.prediction_finished.emit({'status': 'error', 'error_message': 'Models not loaded in worker.'})
                return

            input_df = pd.DataFrame([input_dict_for_prediction])
            pred_lr = self.pipeline_lr.predict(input_df)[0]
            pred_rf = self.pipeline_rf.predict(input_df)[0]
            pred_svm = self.pipeline_svm.predict(input_df)[0]
            
            # Simple ensemble: majority vote
            preds = [pred_lr, pred_rf, pred_svm]
            final_pred = max(set(preds), key=preds.count)

            self.prediction_finished.emit({'status': 'success', 'final_pred': final_pred})
        except ValueError as ve:
            self.prediction_finished.emit({'status': 'error', 'error_type': 'ValueError', 'error_message': str(ve)})
        except Exception as e:
            import traceback
            self.prediction_finished.emit({'status': 'error', 'error_type': 'Exception', 'error_message': str(e), 'trace': traceback.format_exc()})


class HeartDiseasePredictor(QWidget):
    trigger_prediction_signal = pyqtSignal(dict)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Heart Disease Risk Predictor")
        self.setGeometry(100, 100, 700, 750) # Slightly wider for better spacing

        self.stacked_widget = QStackedWidget(self) # Parent it
        self.stacked_widget.setObjectName("MainStackedWidget")

        self.welcome_page_widget = None
        self.main_page_widget = None
        self.enter_button = None

        self.pipeline_lr, self.pipeline_rf, self.pipeline_svm = None, None, None
        self.prediction_thread, self.prediction_worker = None, None

        self.initUI()
        self.load_models_and_setup_worker()
        self.create_db_table() # Ensure SQLite table exists on startup

        print("DEBUG: Application initialized.")

    def create_db_table(self):
        """
        Creates the SQLite table for prediction history if it doesn't exist.
        Modified to allow multiple entries per patient ID by adding an auto-incrementing PRIMARY KEY.
        """
        db_directory = os.path.dirname(DB_FILE_PATH)

        # Ensure the database directory exists
        if not os.path.exists(db_directory):
            try:
                os.makedirs(db_directory)
                print(f"DEBUG: Created database directory: {db_directory}")
            except OSError as e:
                QMessageBox.critical(self, "Directory Creation Failed",
                                     f"Failed to create database directory:\n{db_directory}\n"
                                     f"Error: {e}\n"
                                     "Please check permissions for this path. The application cannot proceed.")
                print(f"[ERROR] Failed to create DB directory: {e}")
                sys.exit(1) # Exit if directory cannot be created

        # Explicitly check for write permissions on the directory
        if not os.access(db_directory, os.W_OK):
            QMessageBox.critical(self, "Permission Denied",
                                 f"No write permissions for database directory:\n{db_directory}\n"
                                 "Please ensure the application has write access to this location. The application cannot proceed.")
            print(f"[ERROR] No write permissions for DB directory: {db_directory}")
            sys.exit(1) # Exit if no write permissions

        try:
            conn = sqlite3.connect(DB_FILE_PATH)
            cursor = conn.cursor()
            print(f"DEBUG: Successfully connected to SQLite database at {DB_FILE_PATH}")

            # Modified CREATE TABLE statement:
            # - Added 'entry_id INTEGER PRIMARY KEY AUTOINCREMENT' for unique record identification
            # - Removed PRIMARY KEY from 'ID' to allow duplicate patient IDs
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS prediction_history (
                    entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ID TEXT,
                    Name TEXT,
                    Age INTEGER,
                    Date TEXT,
                    Time TEXT,
                    Prediction TEXT
                )
            """)
            conn.commit() # Ensure changes are written to disk
            conn.close()
            print(f"DEBUG: SQLite table 'prediction_history' ensured in {DB_FILE_PATH}")
            if os.path.exists(DB_FILE_PATH):
                print(f"DEBUG: Initial DB file size: {os.path.getsize(DB_FILE_PATH)} bytes.")
            else:
                print(f"WARNING: DB file '{DB_FILE_PATH}' still does not exist after create_db_table. This is unexpected after permission checks!")
        except sqlite3.Error as e:
            print(f"[ERROR] SQLite table creation failed: {e}")
            QMessageBox.critical(self, "Database Error", f"Failed to create database table: {e}.\n\n"
                                 f"Please ensure the application has write permissions to the directory:\n{db_directory}")
            sys.exit(1) # Exit on critical database error
        except Exception as e:
            print(f"[ERROR] General error during table creation: {e}")
            QMessageBox.critical(self, "Database Error", f"An unexpected error occurred during database setup: {e}")
            sys.exit(1) # Exit on unexpected critical error


    def initUI(self):
        self.welcome_page_widget = self.create_welcome_page()
        self.welcome_page_widget.setObjectName("WelcomePage")

        self.main_page_widget = self.create_main_page()
        self.main_page_widget.setObjectName("MainPage")

        self.stacked_widget.addWidget(self.welcome_page_widget)
        self.stacked_widget.addWidget(self.main_page_widget)

        main_layout = QVBoxLayout(self)
        main_layout.addWidget(self.stacked_widget)

        self.stacked_widget.setCurrentIndex(0)

    def create_welcome_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setAlignment(Qt.AlignCenter)
        layout.setContentsMargins(20, 50, 20, 50)

        welcome_label = QLabel("Welcome to\nHeart Disease Risk Predictor", page)
        welcome_label.setFont(QFont('Arial', 48, QFont.Bold)) # Increased font size here
        welcome_label.setAlignment(Qt.AlignCenter)
        welcome_label.setStyleSheet("color: #1A237E;")
        layout.addWidget(welcome_label)
        
        layout.addSpacing(40)
        
        self.enter_button = QPushButton("Get Started", page)
        self.enter_button.setFont(QFont('Arial', 16))
        self.enter_button.setMinimumHeight(50)
        self.enter_button.setObjectName("EnterButton")
        self.enter_button.setCursor(Qt.PointingHandCursor)
        self.enter_button.clicked.connect(self.show_main_page_directly)
        layout.addWidget(self.enter_button, 0, Qt.AlignCenter)
        layout.addStretch(1)
        return page

    def show_main_page_directly(self):
        self.stacked_widget.setCurrentIndex(1)

    def create_main_page(self):
        main_page = QWidget()
        main_page_layout = QVBoxLayout(main_page)
        main_page_layout.setContentsMargins(20, 20, 20, 20)

        # Input Fields Group
        input_groupbox = QGroupBox("Patient Information & Clinical Data", main_page)
        form_layout = QGridLayout(input_groupbox)
        font = QFont('Arial', 10)
        self.inputs = {}
        fields_and_options = [
            ('Patient ID', QLineEdit, None), ('Name', QLineEdit, None), ('Age', QLineEdit, None),
            ('Sex', QComboBox, ['Male', 'Female']),
            ('Chest Pain Type', QComboBox, ['Typical Angina', 'Atypical Angina', 'Non-Anginal Pain', 'Asymptomatic']),
            ('Resting Blood Pressure', QLineEdit, None), ('Cholesterol', QLineEdit, None),
            ('Fasting Blood Sugar', QComboBox, ['True', 'False']),
            ('Exercise-Induced Angina', QComboBox, ['Yes', 'No']),
            ('ST Depression', QLineEdit, None),
            ('Number of Major Vessels', QComboBox, ['0', '1', '2', '3']),
            ('Thalassemia Type', QComboBox, ['Normal', 'Fixed Defect', 'Reversible Defect'])
        ]
        for i, (label_text, widget_type, options_list) in enumerate(fields_and_options):
            lbl = QLabel(label_text + ":", input_groupbox)
            lbl.setFont(font)
            form_layout.addWidget(lbl, i, 0, alignment=Qt.AlignRight | Qt.AlignVCenter)
            if widget_type == QLineEdit:
                widget = QLineEdit(input_groupbox)
            else:
                widget = QComboBox(input_groupbox)
                if options_list:
                    widget.addItems(options_list)
            widget.setMinimumHeight(30)
            form_layout.addWidget(widget, i, 1)
            self.inputs[label_text] = widget
        
        self.predict_button = QPushButton("Analyze Risk", input_groupbox)
        self.predict_button.setObjectName("PredictButton")
        self.predict_button.setFont(QFont('Arial', 12, QFont.Bold))
        self.predict_button.setMinimumHeight(40)
        self.predict_button.setCursor(Qt.PointingHandCursor)
        self.predict_button.clicked.connect(self.prepare_prediction_threaded)
        form_layout.addWidget(self.predict_button, len(fields_and_options), 0, 1, 2, alignment=Qt.AlignCenter)
        
        main_page_layout.addWidget(input_groupbox)

        # Results Group
        results_groupbox = QGroupBox("Prediction Results", main_page)
        results_layout = QVBoxLayout(results_groupbox)

        self.result_label = QLabel("Prediction: ", results_groupbox)
        self.result_label.setObjectName("ResultLabel")
        self.result_label.setFont(QFont('Arial', 14, QFont.Bold))
        results_layout.addWidget(self.result_label)
        
        self.suggestion_label = QLabel("Suggestions: ", results_groupbox)
        self.suggestion_label.setObjectName("SuggestionLabel")
        self.suggestion_label.setFont(QFont('Arial', 10))
        self.suggestion_label.setWordWrap(True)
        results_layout.addWidget(self.suggestion_label)
        main_page_layout.addWidget(results_groupbox)
        
        # History Group
        history_groupbox = QGroupBox("Prediction History", main_page)
        history_section_layout = QVBoxLayout(history_groupbox)
        h_search_layout = QHBoxLayout()
        self.search_id_input = QLineEdit(history_groupbox)
        self.search_id_input.setPlaceholderText("Search by Patient ID")
        self.search_id_input.setMinimumHeight(30)
        h_search_layout.addWidget(self.search_id_input)
        self.search_history_button = QPushButton("Search", history_groupbox)
        self.search_history_button.setObjectName("SearchHistoryButton")
        self.search_history_button.setMinimumHeight(30)
        self.search_history_button.setCursor(Qt.PointingHandCursor)
        self.search_history_button.clicked.connect(self.search_history)
        h_search_layout.addWidget(self.search_history_button)
        history_section_layout.addLayout(h_search_layout)
        self.history_display = QTextEdit(history_groupbox)
        self.history_display.setReadOnly(True)
        history_section_layout.addWidget(self.history_display)
        main_page_layout.addWidget(history_groupbox)

        main_page_layout.addStretch(1)
        return main_page

    def load_models_and_setup_worker(self):
        models_loaded_successfully = False
        try:
            # Ensure model files exist before attempting to load
            for path in [LOGISTIC_MODEL_PATH, RF_MODEL_PATH, SVM_MODEL_PATH]:
                if not os.path.exists(path):
                    raise FileNotFoundError(f"Missing model file: {path}")

            with open(LOGISTIC_MODEL_PATH, 'rb') as f_lr, \
                 open(RF_MODEL_PATH, 'rb') as f_rf, \
                 open(SVM_MODEL_PATH, 'rb') as f_svm:
                self.pipeline_lr, self.pipeline_rf, self.pipeline_svm = pickle.load(f_lr), pickle.load(f_rf), pickle.load(f_svm)
            print("DEBUG: Models loaded successfully.")
            models_loaded_successfully = True
        except FileNotFoundError as e:
            self._handle_load_model_error(f"Model file not found: {e}.\n"
                                         f"Please ensure all model files (.pkl) are in the same directory as this script:\n{BASE_DIR}")
        except Exception as e:
            self._handle_load_model_error(f"Model load failed: {e}")

        if models_loaded_successfully:
            if not (self.prediction_thread and self.prediction_thread.isRunning()):
                self.prediction_thread = QThread(self)
                self.prediction_worker = PredictionWorker(self.pipeline_lr, self.pipeline_rf, self.pipeline_svm)
                self.prediction_worker.moveToThread(self.prediction_thread)
                self.trigger_prediction_signal.connect(self.prediction_worker.execute_prediction)
                self.prediction_worker.prediction_finished.connect(self.handle_prediction_result)
                self.prediction_thread.start()
                print("DEBUG: Prediction worker thread started.")
        else:
            print("[ERROR] Prediction worker NOT started due to model loading failure.")
            if hasattr(self, 'predict_button') and self.predict_button:
                self.predict_button.setEnabled(False)
                self.predict_button.setText("Models Failed to Load")

    def _handle_load_model_error(self, message):
        print(f"[ERROR] Model Loading: {message}")
        QMessageBox.critical(self, "Model Loading Error", message)

    def get_recommendation(self, prediction_level):
        disclaimer = (
            "<b><u>Important Disclaimer:</u> The following are NOT medical advice but general information. "
            "This application CANNOT provide clinically proven suggestions like a doctor. "
            "Always consult a qualified healthcare professional for any health concerns or before making any decisions "
            "related to your health. Do not disregard or delay seeking professional medical advice because of "
            "information from this tool.</b><br><br>"
        )
        recommendations = {
            'Low': ("<b>Risk Level: Low</b><br>"
                    "General Information: Maintaining a heart-healthy lifestyle is generally recommended, focusing on "
                    "balanced nutrition, regular physical activity, stress management, and routine check-ups."),
            'Moderate': ("<b>Risk Level: Moderate</b><br>"
                         "General Information: Individuals in this category are often encouraged to discuss with their doctor "
                         "about specific lifestyle modifications, such as dietary changes, exercise plans, and regular "
                         "monitoring of blood pressure and cholesterol. Early intervention is key."),
            'High': ("<b>Risk Level: High</b><br>"
                     "General Information: This level suggests a higher likelihood of heart disease. It is strongly "
                     "recommended to consult a healthcare professional immediately for a comprehensive evaluation, "
                     "personalized risk assessment, and potential medical interventions or specialized management plans. "
                     "Adhering to prescribed treatments and lifestyle changes is crucial.")
        }
        default_suggestion = "No specific general information available for this prediction outcome. Please consult your doctor for guidance."
        suggestion_text = recommendations.get(str(prediction_level), default_suggestion)
        return disclaimer + suggestion_text

    def prepare_prediction_threaded(self):
        self.result_label.setText("Prediction: Analyzing...")
        self.suggestion_label.setText("Suggestions: Please wait...")
        if self.predict_button:
            self.predict_button.setEnabled(False)
        try:
            patient_id = self.inputs['Patient ID'].text().strip()
            name = self.inputs['Name'].text().strip() # Corrected: Removed .鉴定
            if not patient_id:
                raise ValueError("Patient ID cannot be empty.")
            if not name:
                raise ValueError("Name cannot be empty.")
            
            # Basic validation for numerical inputs
            for field in ['Age', 'Resting Blood Pressure', 'Cholesterol', 'ST Depression']:
                value = self.inputs[field].text().strip()
                if not value:
                    raise ValueError(f"{field} cannot be empty.")
                if field in ['Age', 'Resting Blood Pressure', 'Cholesterol']:
                    if not value.isdigit():
                        raise ValueError(f"{field} must be a whole number.")
                elif field == 'ST Depression':
                    try:
                        float(value)
                    except ValueError:
                        raise ValueError(f"{field} must be a number.")


            self.current_input_dict = {
                'patient_id': patient_id,
                'name': name,
                'age': int(self.inputs['Age'].text()),
                'sex': self.inputs['Sex'].currentText(),
                'cp': self.inputs['Chest Pain Type'].currentText(),
                'trestbps': int(self.inputs['Resting Blood Pressure'].text()),
                'chol': int(self.inputs['Cholesterol'].text()),
                'fbs': self.inputs['Fasting Blood Sugar'].currentText(),
                'exang': self.inputs['Exercise-Induced Angina'].currentText(),
                'oldpeak': float(self.inputs['ST Depression'].text()),
                'ca': int(self.inputs['Number of Major Vessels'].currentText()),
                'thal': self.inputs['Thalassemia Type'].currentText()
            }
            prediction_data_for_worker = self.current_input_dict.copy()
            # Remove non-model inputs before sending to worker
            if 'patient_id' in prediction_data_for_worker:
                del prediction_data_for_worker['patient_id']
            if 'name' in prediction_data_for_worker:
                del prediction_data_for_worker['name']
            
            if self.prediction_thread and self.prediction_thread.isRunning():
                self.trigger_prediction_signal.emit(prediction_data_for_worker)
            else:
                print("[ERROR] Prediction thread not running. Cannot predict.")
                self.result_label.setText("Prediction: Error (Thread inactive)")
                if self.predict_button:
                    self.predict_button.setEnabled(True)
        except ValueError as ve:
            self.result_label.setText(f"Prediction: Input Error")
            self.suggestion_label.setText(f"Suggestions: Please correct input: {ve}")
            QMessageBox.warning(self, "Input Error", str(ve))
            if self.predict_button:
                self.predict_button.setEnabled(True)
        except Exception as e:
            self.result_label.setText("Prediction: GUI Error")
            self.suggestion_label.setText("Suggestions: An unexpected error occurred.")
            print(f"[ERROR] GUI prep error: {e}")
            QMessageBox.critical(self, "Application Error", f"An unexpected error occurred during prediction setup: {e}")
            if self.predict_button:
                self.predict_button.setEnabled(True)

    def handle_prediction_result(self, result_data):
        if result_data.get('status') == 'success':
            final_pred = result_data.get('final_pred')
            emoji_map = {'Low': '✅ Low', 'Moderate': '⚠ Moderate', 'High': '❗ High'}
            self.result_label.setText(f"Prediction: {emoji_map.get(str(final_pred), str(final_pred))}")
            self.suggestion_label.setText(self.get_recommendation(str(final_pred)))
            
            if hasattr(self, 'current_input_dict') and self.current_input_dict:
                now = datetime.now()
                history_entry = {
                    'ID': self.current_input_dict['patient_id'],
                    'Name': self.current_input_dict['name'],
                    'Age': self.current_input_dict['age'],
                    'Date': now.strftime('%Y-%m-%d'),
                    'Time': now.strftime('%H:%M:%S'),
                    'Prediction': str(final_pred)
                }
                
                try:
                    conn = sqlite3.connect(DB_FILE_PATH)
                    cursor = conn.cursor()
                    print(f"DEBUG: Connected to DB for saving at {DB_FILE_PATH}")
                    
                    # Modified INSERT statement:
                    # - Now uses INSERT INTO to add new rows
                    # - 'entry_id' is omitted as it's AUTOINCREMENT
                    columns = ', '.join(history_entry.keys())
                    placeholders = ', '.join(['?' for _ in history_entry.keys()])
                    cursor.execute(f"INSERT INTO prediction_history ({columns}) VALUES ({placeholders})",
                                   tuple(history_entry.values()))
                    conn.commit()
                    conn.close()
                    print(f"DEBUG: Prediction saved and committed to SQLite history for ID: {history_entry['ID']}.")
                    if os.path.exists(DB_FILE_PATH):
                        current_db_size = os.path.getsize(DB_FILE_PATH)
                        print(f"DEBUG: DB file size after save: {current_db_size} bytes.")
                    else:
                        print(f"ERROR: DB file '{DB_FILE_PATH}' DOES NOT EXIST after saving! Check directory permissions!")
                        QMessageBox.critical(self, "Save Failed",
                                             f"Database file '{DB_FILE_PATH}' does not exist after saving.\n"
                                             "This indicates a critical write permission issue.\n"
                                             "Please ensure the application has write access to the directory:\n"
                                             f"{os.path.dirname(DB_FILE_PATH)}")
                except sqlite3.Error as e:
                    print(f"[ERROR] Failed to save prediction to SQLite: {e}")
                    QMessageBox.warning(self, "Database Error", f"Could not save prediction history: {e}.\n\n"
                                        f"Please ensure the application has write permissions to the directory:\n{os.path.dirname(DB_FILE_PATH)}")
                except Exception as e:
                    print(f"[ERROR] Unexpected error while saving to SQLite: {e}")
                    QMessageBox.warning(self, "Database Error", f"An unexpected error occurred while saving history: {e}")
                
                # Clear current_input_dict after saving
                del self.current_input_dict
        else:
            error_msg = result_data.get('error_message', 'Unknown error')
            self.result_label.setText("Prediction: Error")
            self.suggestion_label.setText(f"Suggestions: {error_msg}")
            if 'trace' in result_data and result_data['trace']:
                print(f"--- Worker Traceback ---\n{result_data['trace']}")
            QMessageBox.warning(self, "Prediction Worker Error", f"Error: {error_msg}. Details in console if available.")
        
        if self.predict_button:
            self.predict_button.setEnabled(True)

    def search_history(self):
        search_id = self.search_id_input.text().strip()
        if not search_id:
            QMessageBox.information(self, "Search Info", "Please enter Patient ID.")
            self.history_display.clear() # Clear display if search ID is empty
            return
        
        self.history_display.clear() # Clear previous search results

        print(f"DEBUG: Attempting to search DB file at: {DB_FILE_PATH} for ID: {search_id}")
        if not os.path.exists(DB_FILE_PATH):
            print(f"WARNING: DB file '{DB_FILE_PATH}' DOES NOT EXIST during search! History cannot be loaded.")
            self.history_display.setText("Database file not found. History cannot be loaded. Please ensure a prediction has been made and saved.")
            QMessageBox.warning(self, "Search Error",
                                f"Database file not found at:\n{DB_FILE_PATH}\n"
                                "Please ensure a prediction has been made and saved to create the database.")
            return
        else:
            file_size_bytes = os.path.getsize(DB_FILE_PATH)
            print(f"DEBUG: DB file '{DB_FILE_PATH}' exists for search, size is {file_size_bytes} bytes.")
            if file_size_bytes < 100: # Very small, might be almost empty or just schema
                print("WARNING: DB file seems too small. Might be empty or only contains schema.")

        try:
            conn = sqlite3.connect(DB_FILE_PATH)
            cursor = conn.cursor()
            print(f"DEBUG: Connected to DB for searching at {DB_FILE_PATH}")
            
            # Select all columns to display, including the new entry_id if desired
            cursor.execute("SELECT entry_id, ID, Name, Age, Date, Time, Prediction FROM prediction_history WHERE ID = ?", (search_id,))
            columns = [description[0] for description in cursor.description] # Get column names
            rows = cursor.fetchall() # Get all matching rows
            
            conn.close()

            if rows:
                display_text = f"--- History for Patient ID: {search_id} ---\n\n"
                df_history_display = pd.DataFrame(rows, columns=columns)
                self.history_display.setText(df_history_display.to_string(index=False))
            else:
                self.history_display.setText(f"No history found for Patient ID: {search_id}")
        except sqlite3.Error as e:
            self.history_display.setText(f"Error searching history: {e}")
            print(f"[ERROR] History search (SQLite): {e}")
            QMessageBox.critical(self, "Database Search Error", f"Failed to search history: {e}")
        except Exception as e:
            self.history_display.setText(f"An unexpected error occurred: {e}")
            print(f"[ERROR] Unexpected error in history search: {e}")
            QMessageBox.critical(self, "Application Error", f"An unexpected error occurred during history search: {e}")


    def closeEvent(self, event):
        # Gracefully quit the prediction thread if it's running
        if self.prediction_thread and self.prediction_thread.isRunning():
            self.prediction_thread.quit()
            # Wait for the thread to finish, with a timeout
            if not self.prediction_thread.wait(2000): # Increased timeout to 2 seconds
                self.prediction_thread.terminate() # Force terminate if it doesn't quit
                self.prediction_thread.wait()
            print("DEBUG: Prediction thread stopped.")
        event.accept()

# Ensure the application starts correctly when this file is run directly
if __name__ == '__main__':
    # This block is usually in main.py, but for self-contained testing,
    # it's temporarily included here.
    # In your actual setup, main.py should handle this part.

    # Ensure BASE_DIR and DB_FILE_PATH are printed at the very start
    # even before app creation if gui_app.py is run directly for testing.
    BASE_DIR_TEST = os.path.dirname(os.path.abspath(__file__))
    
    # DB_FILE_PATH is already determined globally at the top of the script.
    # We simply use it here. No need for temp_db_file_path or global declaration.
    print(f"DEBUG (Direct Run): BASE_DIR is {BASE_DIR_TEST}")
    print(f"DEBUG (Direct Run): DB_FILE_PATH is {DB_FILE_PATH}") # Use the globally determined path

    app = QApplication(sys.argv)
    
    # Load stylesheet
    # Make sure styles.qss is in the same directory as this script
    STYLES_PATH_TEST = os.path.join(BASE_DIR_TEST, "styles.qss")
    if os.path.exists(STYLES_PATH_TEST):
        with open(STYLES_PATH_TEST, "r") as f:
            app.setStyleSheet(f.read())
            print(f"DEBUG: Loaded stylesheet from {STYLES_PATH_TEST}")
    else:
        print(f"DEBUG: Stylesheet {STYLES_PATH_TEST} not found. Using default styles.")

    window = HeartDiseasePredictor()
    window.show()
    sys.exit(app.exec_())
