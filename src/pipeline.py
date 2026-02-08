import pandas as pd
import numpy as np
import re
import json
import logging
import csv
from datetime import datetime
from pathlib import Path
import pycountry
from word2number import w2n
from concurrent.futures import ThreadPoolExecutor
import psycopg


class Pipeline:

    def __init__(self, config_path):
        with open(config_path, "r") as file:
            config = json.load(file)
            file.close()

        self.source = config["source"]
        self.destination = config["destination"]
        self.colection = config["collection"]
        logging.basicConfig(
            level=logging.DEBUG,
            format = "%(asctime)s - %(levelname)s - %(message)s"
        )

        logging.info("Pipeline Started")

    
    def collecting_data(self):
        logging.info("Starting Collection Data")

        collected_data = []
        header = None

        source_path = Path(self.source)
        output_path = Path(self.colection) / "all_raw_data.csv"

        try:
            for filepath in source_path.iterdir():

                if filepath.suffix == ".csv":
                    with open(filepath, "r", encoding="utf-8", newline="") as f:
                        reader = csv.reader(f)
                        file_header = next(reader)

                        if header is None:
                            header = file_header
                            collected_data.append(header)

                        collected_data.extend(reader)

                    logging.info(f"{filepath.name} collected successfully")
                
                elif filepath.suffix == ".json":
                    with open(filepath, "r", encoding="utf-8") as f:
                        data = json.load(f)

                        if isinstance(data, list) and len(data) > 0:
                            if header is None:
                                header = list(data[0].keys())
                                collected_data.append(header)

                            for row in data:
                                collected_data.append([row.get(col) for col in header])

                    logging.info(f"{filepath.name} collected successfully")

                else:
                    logging.warning(f"Extension not supported: {filepath.name}")
            
        except Exception as e:
            logging.critical("Collection failed", exc_info=True)
            return
    
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerows(collected_data)

        except Exception as e:
            logging.critical("Writing output failed", exc_info=True)
            return
        
        logging.info(f"Generated new file {output_path}")
        logging.info("Collection ends")
                

    def extract_data(self):
        logging.info("Start Extracting")

        collected_path = Path(self.colection) / "all_raw_data.csv"
        try:
            with open(collected_path, mode="r", encoding="utf-8") as file:
                data = list(csv.DictReader(file))
        except Exception as e:
            logging.critical("Collection failed", exc_info=True)
            return
        
        logging.info("ends Extracting")
        return data
    

    def clean_product_regex(self, product):
        if not isinstance(product, str):
         product = str(product)

        # Normalize variations of "mouse"
        if re.match(r'mouse', product, re.IGNORECASE):
            return 'mouse'
        # Normalize variations of "ecran"
        if re.match(r'ecran', product, re.IGNORECASE):
            return 'ecran'
        return product.lower().strip()
    

    def clean_categorie_regex(self,categorie):
        if not isinstance(categorie, str):
            categorie = str(categorie)
        
        # Normalize variations of "Accessoire"
        if re.match(r'accessoire', categorie, re.IGNORECASE):
            return 'accessoire'
        
        # Normalize variations of 'Informatique'
        if re.match(r'informatique', categorie, re.IGNORECASE):
            return 'informatique'
        
        # Normalize variations of 'Electronique
        if re.match(r'electronique', categorie, re.IGNORECASE):
            return 'electronique'
        
        return categorie.lower().strip()


    def country_full_name(self, code):
        try:
            return pycountry.countries.get(alpha_2=code.upper()).name
        except AttributeError as e:
            if len(code) == 2:
                logging.warning(f"Invalid country code: {code}")
                return
            return code


    def word_to_number(self, text):
        try:
            return w2n.word_to_num(text)
        except ValueError as e:
            return text
            


    def clean_date(self, date_str):
        date_str = str(date_str).replace('/', '-')
        parts = date_str.split('-')
        
        try:
            # Try normal YYYY-MM-DD
            return datetime.strptime(date_str, "%Y-%m-%d").strftime("%Y/%m/%d")
        except ValueError:
            # If fails and first part is year and second > 12, swap month/day
            if len(parts) == 3 and int(parts[1]) > 12:
                new_date_str = f"{parts[0]}-{parts[2]}-{parts[1]}"
                try:
                    return datetime.strptime(new_date_str, "%Y-%m-%d").strftime("%Y/%m/%d")
                except ValueError:
                    return None
            else:
                # Try MM-DD-YYYY
                try:
                    return datetime.strptime(date_str, "%m-%d-%Y").strftime("%Y/%m/%d")
                except ValueError:
                    return None


    def transform_data(self, data):

        logging.info("Start Extracting")
        
        #Using pandas to transfer the data
        df = pd.DataFrame(data)
        df = df.drop_duplicates()

        df['date'] = df['date'].apply(self.clean_date)

        df['produit'].fillna('unknown', inplace=True)
        df['produit'] = df['produit'].astype(str).apply(self.clean_product_regex).str.lower().str.strip()
        
        # Step 1: Replace empty strings and 'NaN' strings with np.nan
        df['quantite'] = df['quantite'].replace(['', 'NaN'], np.nan)
        # Step 2: Convert everything to numeric, invalid parsing becomes NaN
        df['quantite'] = pd.to_numeric(df['quantite'], errors='coerce')
        # Step 3: Fill NaN with 0
        df['quantite'] = df['quantite'].fillna(0)
        # Step 4: Convert to nullable integer type
        df['quantite'] = df['quantite'].astype('Int64')
        # Step 5: Replace negative numbers with 0
        df['quantite'] = df['quantite'].clip(lower=0)

        df['client_id'] = df['client_id'].fillna('uncknown')
        
        df['prix_unitaire'] = df['prix_unitaire'].apply(self.word_to_number)
        df['prix_unitaire'] = df['prix_unitaire'].replace(['', 'NaN'], np.nan)
        df['prix_unitaire'] = (
            pd.to_numeric(df['prix_unitaire'], errors='coerce')
        )
        df['prix_unitaire'] = df['prix_unitaire'].fillna(
            df.groupby('produit')['prix_unitaire']
              .transform('mean')
              .round(2)
        )
        df['prix_unitaire'] = df['prix_unitaire'].astype(float)

        df['categorie'].fillna('unknown', inplace=True)
        df['categorie'] = df['categorie'].astype(str).apply(self.clean_categorie_regex)

        df['moyen_paiement'] = df['moyen_paiement'].str.lower().str.strip()

        df['commentaire']= df["commentaire"].fillna("No comment")
        df['quantite_issue'] = df['commentaire'].str.contains('quantité', case=False, na=False)
        df['prix_issue'] = df['commentaire'].str.contains('prix', case=False, na=False)
        df['date_issue'] = df['commentaire'].str.contains('date', case=False, na=False)
        df['retard'] = df['commentaire'].str.contains('retard', case=False, na=False)
        df['suspicious_order'] = df['commentaire'].str.contains('duplicate|suspect|annulé', case=False, na=False)

        df['pays'] = df['pays'].apply(self.country_full_name)

        logging.info("End Tranfroming Data")
        return df.to_dict(orient='records')
    
    def load_data(self, data):
        # We will use Postgress to store data 
        # And also we will create a dashboard using api or PowerBI
        
        logging.info("Starting loading Data")

        with psycopg.connect(
            host="localhost",
            port="5432",
            dbname="pipeline-1",
            user="postgres",
            password="admin"
        ) as conn:
            logging.info("Connection with Success")
            with conn.cursor() as cur:
                logging.info("Starting Creating Table")
                cur.execute("""

                    CREATE TABLE IF NOT EXISTS commands(
                            id SERIAL PRIMARY KEY,
                            produit VARCHAR(50),
                            quantite INT,
                            prix_unitaire DECIMAL,
                            client_id VARCHAR(10),
                            categorie VARCHAR(50),
                            moyen_paiement VARCHAR(50),
                            statut_commande VARCHAR(50),
                            commentaire VARCHAR(150),
                            pays VARCHAR(50),
                            quantite_issue BOOLEAN,
                            prix_issue BOOLEAN,
                            date_issue BOOLEAN,
                            retard BOOLEAN,
                            suspicious_order BOOLEAN

                            )

                """)
                logging.info("Table commands Create with success")
                logging.info("Starting Inserting Data")

                cur.executemany("""

                    INSERT INTO commands (
                                produit,
                                quantite,
                                prix_unitaire,
                                client_id,
                                categorie,
                                moyen_paiement,
                                statut_commande,
                                commentaire,
                                pays,
                                quantite_issue,
                                prix_issue,
                                date_issue,
                                retard,
                                suspicious_order
                            
                    ) VALUES (
                                %(produit)s,
                                %(quantite)s,
                                %(prix_unitaire)s,
                                %(client_id)s,
                                %(categorie)s,
                                %(moyen_paiement)s,
                                %(statut_commande)s,
                                %(commentaire)s,
                                %(pays)s,
                                %(quantite_issue)s,
                                %(prix_issue)s,
                                %(date_issue)s,
                                %(retard)s,
                                %(suspicious_order)s
                                )         

                    """,
                    data
                )
            logging.info("Data Inserted with success")
            


        
    
    def run(self):
        self.collecting_data()
        print("====================")
        data = self.extract_data()
        print("====================")
        data = self.transform_data(data)
        print("====================")
        self.load_data(data)


pipeline = Pipeline(Path(__file__).resolve().parent.parent/"config.json")

pipeline.run()
