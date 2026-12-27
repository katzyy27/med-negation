import { parseQuery } from './src/lib/parser.ts';

const testCases = [
  'Chest radiographs without pleural effusion',
  'Frontal chest X-rays with no cardiomegaly',
  'PA chest radiographs excluding pleural effusion',
  'Chest radiographs free of edema',
  'no pleural effusion',
  'Chest radiographs without pneumonia',
  'Chest radiographs without pleural effusion and without cardiomegaly'
];

console.log('Testing parser with 7 test cases:');
console.log('');

for (const query of testCases) {
  const result = parseQuery(query);
  console.log(`Query: "${query}"`);
  console.log(`  finding: ${result.finding}`);
  console.log(`  isSupported: ${result.isSupported}`);
  console.log(`  error: ${result.error || 'none'}`);
  console.log('');
}